"""Reproduce full FMA QA, a stratified pilot, and measured feature extraction.

Run each phase in a fresh Python process so memory measurements are comparable.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import threading
import time

# Avoid nested BLAS/OpenMP pools competing with the four audio workers.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

from music_popularity.fma.common import file_hash, load_json, new_directory, object_hash, write_json


def working_set_bytes():
    if os.name != "nt":
        return None
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in (
                "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                "PagefileUsage", "PeakPagefileUsage")]
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.WorkingSetSize)


class Measurement:
    def __enter__(self):
        self.stop = threading.Event()
        self.samples = []
        self.started, self.cpu_started = time.perf_counter(), time.process_time()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.thread.start()
        return self

    def _sample(self):
        while not self.stop.is_set():
            value = working_set_bytes()
            if value is not None:
                self.samples.append(value)
            self.stop.wait(0.2)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.result = {
            "wall_seconds": time.perf_counter() - self.started,
            "process_cpu_seconds": time.process_time() - self.cpu_started,
            "sampled_peak_working_set_bytes": max(self.samples) if self.samples else None,
            "rss_sample_interval_seconds": 0.2,
            "status": "failed" if exc[0] else "complete",
        }


def distributions(frame, destination):
    destination.mkdir(parents=True, exist_ok=True)
    frame.groupby(["split", "genre"]).size().rename("n").reset_index().to_csv(
        destination / "split-genres.csv", index=False)
    summary = []
    for split, group in [("all", frame), *frame.groupby("split")]:
        for column in ("listens", "log_listens", "actual_duration", "rms", "clipping_ratio", "silence_ratio"):
            if column in group:
                item = group[column].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).to_dict()
                summary.append({"split": split, "column": column, **item})
    pd.DataFrame(summary).to_csv(destination / "distributions.csv", index=False)
    checks = {
        "rows": len(frame), "split_counts": frame.split.value_counts().to_dict(),
        "genre_counts": frame.genre.value_counts().to_dict(),
        "zero_listens": int((frame.listens == 0).sum()),
        "missing_genre": int(frame.genre.eq("unknown").sum()),
        "duplicate_track_ids": int(frame.track_id.duplicated().sum()),
        "duplicate_pcm_hashes": int(frame.audio_hash.duplicated().sum()),
    }
    from music_popularity.fma.data.manifest import _known_id
    for column in ("artist_id", "album_id"):
        groups = frame.loc[frame[column].map(_known_id)].groupby(column).split.nunique()
        checks[f"cross_split_{column}_groups"] = int((groups > 1).sum())
        assert not (groups > 1).any()
    assert not frame.track_id.duplicated().any() and not frame.audio_hash.duplicated().any()
    assert np.isfinite(frame.log_listens).all()
    if "rms" in frame:
        checks["quality_flags_not_additional_exclusions"] = {
            "rms_below_1e-5": int((frame.rms < 1e-5).sum()),
            "clipping_ratio_above_0.01": int((frame.clipping_ratio > 0.01).sum()),
            "silence_ratio_above_0.95": int((frame.silence_ratio > 0.95).sum()),
        }
    write_json(destination / "cohort-checks.json", checks)
    return checks


def select_pilot(parent, dataset, seed=42):
    source = Path("data/processed") / parent
    frame = pd.read_parquet(source / "manifest.parquet")
    rng = np.random.default_rng(seed)
    chosen = []
    allocations = []
    for split, total in (("training", 800), ("validation", 100), ("test", 100)):
        candidates = frame.loc[frame.split.eq(split)]
        counts = candidates.groupby("genre", sort=True).size()
        if len(candidates) < total or len(counts) > total:
            raise ValueError(f"Cannot select {total} tracks from {split}")
        # Preserve every genre, then apportion remaining capacity proportionally.
        capacity = counts - 1
        quota = capacity.astype(float) * 0 if total == len(counts) else capacity / capacity.sum() * (total - len(counts))
        allocation = np.floor(quota).astype(int) + 1
        remainder = total - int(allocation.sum())
        for genre in (quota - np.floor(quota)).sort_values(ascending=False, kind="stable").index[:remainder]:
            allocation.loc[genre] += 1
        for genre, number in allocation.items():
            group = candidates.loc[candidates.genre.eq(genre)].sort_values("track_id")
            chosen.append(group.iloc[rng.choice(len(group), int(number), replace=False)])
            allocations.append({"split": split, "genre": genre, "parent_n": int(counts[genre]), "pilot_n": int(number)})
    pilot = pd.concat(chosen).sort_values("track_id").reset_index(drop=True)
    assert len(pilot) == 1000 and not pilot.track_id.duplicated().any()
    provenance = load_json(source / "provenance.json")
    provenance.update(dataset=dataset, pilot=True, parent_dataset=parent,
                      parent_manifest_sha256=file_hash(source / "manifest.parquet"),
                      selection={"seed": seed, "method": "fixed 800/100/100 official splits; minimum one per genre then proportional largest remainder; random without replacement", "uses_targets": False},
                      cohort_hash=object_hash(pilot[["track_id", "split", "audio_hash"]].to_dict("records")))
    with new_directory(Path("data/processed") / dataset) as out:
        pilot.to_parquet(out / "manifest.parquet", index=False)
        pd.DataFrame(columns=["track_id", "reason"]).to_csv(out / "exclusions.csv", index=False)
        pd.DataFrame(allocations).to_csv(out / "selection-allocation.csv", index=False)
        write_json(out / "provenance.json", provenance)
        checks = distributions(pilot, out / "qa-summary")
        write_json(out / "qa.json", {**checks, "parent_qa_applied": True, "selected_before_qa": 1000, "included": 1000, "excluded": 0})
    return str(Path("data/processed") / dataset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["qa", "select", "extract"])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--parent", default="fma-medium-v1")
    parser.add_argument("--config")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    result = {"phase": args.phase, "arguments": vars(args), "python": platform.python_version(),
              "platform": platform.platform(), "native_threads": 1}
    try:
        with Measurement() as measurement:
            if args.phase == "qa":
                from music_popularity.fma.data.manifest import prepare
                directory = prepare(args.config or "configs/fma/data-qa.toml", args.dataset)
                frame = pd.read_parquet(directory / "manifest.parquet")
                result["cohort"] = distributions(frame, directory / "qa-summary")
                exclusions = pd.read_csv(directory / "exclusions.csv")
                exclusions.reason.value_counts().rename_axis("reason").rename("n").to_csv(directory / "qa-summary/exclusion-counts.csv")
            elif args.phase == "select":
                result["directory"] = select_pilot(args.parent, args.dataset)
            elif args.phase == "extract":
                from music_popularity.fma.data.extract import extract
                extract(args.dataset, args.config or "configs/fma/features.toml", workers=args.workers)
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result.update(measurement.result)
        write_json(output, result)
        print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
