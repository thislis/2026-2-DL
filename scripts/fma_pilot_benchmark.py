"""Profile real FMA pilot inputs without evaluating the test split.

Run from the repository root. Each step benchmark uses a fresh subprocess so
CPU/CUDA allocator peaks from earlier models do not contaminate later results.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class MemorySampler:
    """Sample RSS using psutil or the Windows API without extra dependencies."""

    def __init__(self):
        try:
            import psutil
            self.process = psutil.Process()
        except ImportError:
            self.process = None
        self.windows_rss = None
        self.lifetime_peak = None
        if self.process is None and os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class Counters(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                    (name, ctypes.c_size_t) for name in (
                        "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                        "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                        "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

            kernel = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            api = ctypes.WinDLL("psapi", use_last_error=True)
            api.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
            api.GetProcessMemoryInfo.restype = wintypes.BOOL

            def read_rss():
                values = Counters()
                values.cb = ctypes.sizeof(values)
                if not api.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(values), values.cb):
                    raise ctypes.WinError(ctypes.get_last_error())
                self.lifetime_peak = values.PeakWorkingSetSize
                return values.WorkingSetSize

            self.windows_rss = read_rss
        self.peak = None
        self.baseline = None
        self.stop = threading.Event()
        self.thread = None

    def _sample(self):
        if self.process is not None or self.windows_rss is not None:
            rss = self.process.memory_info().rss if self.process is not None else self.windows_rss()
            self.peak = max(self.peak or 0, rss)
            return rss
        return None

    def __enter__(self):
        self.baseline = self._sample()

        def monitor():
            while not self.stop.wait(0.02):
                self._sample()

        self.thread = threading.Thread(target=monitor, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self._sample()
        self.stop.set()
        self.thread.join()

    def result(self):
        return {
            "rss_baseline_bytes": self.baseline,
            "rss_sampled_peak_bytes": self.peak,
            "rss_sampling_interval_seconds": 0.02,
            "rss_source": "psutil current process" if self.process else ("Windows GetProcessMemoryInfo" if self.windows_rss else "unavailable"),
            "process_lifetime_peak_working_set_bytes": self.lifetime_peak,
        }


def setup(args):
    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.manual_seed_all(args.seed)
    return torch


def environment(torch, args):
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "logical_cpus": os.cpu_count(), "torch_threads": args.threads,
        "torch_interop_threads": 1, "seed": args.seed,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory if args.device == "cuda" else None,
        "cudnn_benchmark": False, "cudnn_deterministic": True,
        "precision": "float32, no autocast",
    }


def gpu_peaks(torch, device):
    if device != "cuda":
        return {"cuda_peak_allocated_bytes": None, "cuda_peak_reserved_bytes": None}
    torch.cuda.synchronize()
    return {
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }


def step_worker(args):
    import numpy as np
    from torch.utils.data import DataLoader
    from music_popularity.fma.models import build_model
    from music_popularity.fma.training import ProcessedDataset, _TorchDataset, _settings

    torch = setup(args)
    directory = Path("data/processed") / args.dataset
    if not (directory / "features-complete.json").is_file():
        raise ValueError("Completed feature extraction is required")
    data = ProcessedDataset(directory)
    config, training = _settings(Path("configs/fma/models") / f"{args.kind}.toml")
    batch_size = args.batch_size or training["batch_size"]
    indices = np.random.default_rng(args.seed).permutation(data.indices("training"))[:batch_size]
    if len(indices) != batch_size:
        raise ValueError("Not enough training tracks for requested batch size")
    # Same seed and IDs for CPU and CUDA. No test inputs or validation labels.
    loader = DataLoader(_TorchDataset(data, indices, data.genres, args.kind != "ft"),
                        batch_size=batch_size, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    model = build_model(config, data.n_genres).to(args.device).train()
    # Fusion measures unfrozen backpropagation (the more expensive phase).
    if args.kind == "fusion":
        encoders = list(model.audio_encoder.parameters()) + list(model.tabular_encoder.parameters())
        encoder_ids = {id(p) for p in encoders}
        groups = [
            {"params": [p for p in model.parameters() if id(p) not in encoder_ids],
             "lr": training["learning_rate"]},
            {"params": encoders, "lr": training["encoder_learning_rate"]},
        ]
    else:
        groups = [{"params": model.parameters(), "lr": training["learning_rate"]}]
    optimizer = torch.optim.AdamW(groups, weight_decay=training["weight_decay"])

    def step():
        mel, numeric, genre, mask, target = (item.to(args.device) for item in batch)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(mel, numeric, genre, mask)
        loss = torch.nn.functional.mse_loss(prediction, target)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), training["gradient_clip"])
        optimizer.step()
        if args.device == "cuda":
            torch.cuda.synchronize()
        return float(loss.detach())

    for _ in range(args.warmup):
        step()
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    durations, losses = [], []
    cpu_started = time.process_time()
    with MemorySampler() as memory:
        for _ in range(args.steps):
            started = time.perf_counter()
            losses.append(step())
            durations.append(time.perf_counter() - started)
    cpu_seconds = time.process_time() - cpu_started
    result = {
        "mode": "steps", "dataset": args.dataset, "kind": args.kind, "device": args.device,
        "model_config": config, "batch_size": batch_size,
        "training_track_ids": data.manifest.iloc[indices].track_id.astype(int).tolist(),
        "warmup_steps": args.warmup, "measured_steps": args.steps,
        "step_seconds": durations, "mean_step_seconds": float(np.mean(durations)),
        "median_step_seconds": float(np.median(durations)),
        "samples_per_second": batch_size * args.steps / sum(durations),
        "measured_cpu_seconds": cpu_seconds, "losses": losses,
        "scope": "Repeated cached real training batch: host-to-device copy, forward, MSE, backward, gradient clipping, AdamW, CUDA synchronization. Excludes imports, data loading, model creation, warmup, validation and checkpoint writes.",
        "fusion_phase": "all encoders trainable; random initialization" if args.kind == "fusion" else None,
        "limitations": "Microbenchmark; not a measured full epoch, model quality result, maximum feasible batch size, electricity or monetary cost.",
        "environment": environment(torch, args), **memory.result(), **gpu_peaks(torch, args.device),
    }
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ("kind", "device", "batch_size", "mean_step_seconds", "samples_per_second")}), flush=True)


def steps(args):
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    results = []
    for kind, device, batch_size in (
        (kind, device, batch_size) for kind in args.kinds for device in args.devices
        for batch_size in (args.batch_sizes or [args.batch_size])
    ):
        suffix = f"-b{batch_size}" if batch_size else "-default"
        destination = output / f"{kind}-{device}{suffix}.json"
        command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "_step",
                   "--dataset", args.dataset, "--kind", kind, "--device", device,
                   "--output", str(destination), "--threads", str(args.threads),
                   "--seed", str(args.seed), "--steps", str(args.steps), "--warmup", str(args.warmup)]
        if batch_size:
            command += ["--batch-size", str(batch_size)]
        print(f"Profiling {kind} on {device}, batch {batch_size or 'default'}...", flush=True)
        started = time.perf_counter()
        subprocess.run(command, check=True)
        result = json.loads(destination.read_text(encoding="utf-8"))
        result["worker_process_seconds"] = time.perf_counter() - started
        write_json(destination, result)
        results.append(result)
        write_json(output / "summary.json", {"complete": False, "results": results})
    write_json(output / "summary.json", {"complete": True, "results": results})


def train_profile(args):
    from music_popularity.fma.training import train
    from music_popularity.artifacts import load_config
    torch = setup(args)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    config = load_config(args.config)
    config.setdefault("training", {}).update(epochs=args.epochs, patience=max(2, args.epochs), num_workers=0)
    if args.batch_size:
        config["training"]["batch_size"] = args.batch_size
    if args.freeze_epochs is not None:
        config["training"]["freeze_epochs"] = args.freeze_epochs
    gc.collect()
    if args.device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    started, cpu_started = time.perf_counter(), time.process_time()
    with MemorySampler() as memory:
        run = train(config, args.dataset, args.run, seed=args.seed, device=args.device,
                    init_ft_run=args.init_ft_run, init_cnn_run=args.init_cnn_run)
        if args.device == "cuda":
            torch.cuda.synchronize()
    result = {
        "mode": "train", "dataset": args.dataset, "run": str(run), "device": args.device,
        "config": config, "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu_started,
        "scope": "Entire existing train() call: processed dataset load, training epochs, validation, background and model artifact writes. Excludes Python/package imports. Never evaluates test.",
        "environment": environment(torch, args), **memory.result(), **gpu_peaks(torch, args.device),
    }
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def positive(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("steps", "_step", "train"):
        item = sub.add_parser(name)
        item.add_argument("--dataset", required=True)
        item.add_argument("--output", required=True)
        item.add_argument("--threads", type=positive, default=min(4, os.cpu_count() or 1))
        item.add_argument("--seed", type=int, default=42)
        item.add_argument("--batch-size", type=positive)
        if name in ("steps", "_step"):
            item.add_argument("--steps", type=positive, default=3)
            item.add_argument("--warmup", type=positive, default=1)
        if name == "steps":
            item.add_argument("--batch-sizes", type=positive, nargs="+")
            item.add_argument("--kinds", choices=["ft", "cnn", "fusion"], nargs="+", default=["ft", "cnn", "fusion"])
            item.add_argument("--devices", choices=["cpu", "cuda"], nargs="+", default=["cpu", "cuda"])
        else:
            item.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
        if name == "_step":
            item.add_argument("--kind", choices=["ft", "cnn", "fusion"], required=True)
        if name == "train":
            item.add_argument("--config", required=True)
            item.add_argument("--run", required=True)
            item.add_argument("--epochs", type=positive, default=1)
            item.add_argument("--freeze-epochs", type=int)
            item.add_argument("--init-ft-run")
            item.add_argument("--init-cnn-run")
    args = parser.parse_args()
    {"steps": steps, "_step": step_worker, "train": train_profile}[args.mode](args)


if __name__ == "__main__":
    main()
