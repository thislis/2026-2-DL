"""Train v2.5 CNN+FT models on matched update budgets. No test-set access during selection."""
from dataclasses import dataclass
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from .artist_moe_data import (evaluate_predictions, fit_history, is_medium, load_frame,
                              prediction_frame, read_history, transform_history)
from .common import file_hash, object_hash, write_json
from .models.artist_moe import ArtistMoE, regression_loss
from .normalized_dataset import NormalizedFMA


@dataclass
class EarlyStopping:
    patience: int
    min_delta: float
    best: float = float("inf")
    reference: float = float("inf")
    waited: int = 0

    def __post_init__(self):
        if self.patience < 1 or not np.isfinite(self.min_delta) or self.min_delta < 0:
            raise ValueError("Invalid early stopping configuration")

    def update(self, error):
        if not np.isfinite(error):
            raise ValueError("Nonfinite validation score")
        save = error < self.best
        self.best = min(self.best, error)
        if error < self.reference - self.min_delta:
            self.reference, self.waited = error, 0
        else:
            self.waited += 1
        return save, self.waited >= self.patience


def stages(schedule, epochs, large_fraction):
    if epochs < 1 or not 0 < large_fraction < 1 or (schedule == "D2" and epochs < 2):
        raise ValueError("Invalid training stages")
    transition = max(1, min(epochs - 1, round(epochs * large_fraction)))
    return {"D0": [("all", epochs)], "D1": [("Medium", epochs)],
            "D2": [("Large", transition), ("Medium", epochs - transition)]}[schedule]


def batches(indices, draws, batch_size, rng):
    """Match the previous experiment's uniform replacement sampling per epoch."""
    if not len(indices) or batch_size < 2 or draws < 2:
        raise ValueError("Invalid epoch size")
    selected = rng.choice(indices, size=draws, replace=True)
    for i in range(0, draws, batch_size):
        yield selected[i:i + batch_size].tolist()


class FusionRows(Dataset):
    """Attach context by track_id without altering the stored T148 schema or cached Mel."""
    def __init__(self, frame, config, table, stats):
        self.rows = frame.reset_index(drop=True)
        split, = self.rows.split.unique()
        self.base = NormalizedFMA(config["dataset"], split, packed_dir=config["packed_dir"],
                                  augment=split == "training" and config["augment"])
        if not np.array_equal(self.base.features["track_id"].numpy(), self.rows.track_id):
            raise ValueError("Mel loader and manifest are not in the same order")
        x, mask = transform_history(self.rows, table, stats)
        self.context, self.mask = torch.from_numpy(x), torch.from_numpy(mask)
        self.available = None
        if stats["mode"] != "none":
            flag = "has_history" if stats["mode"] == "counts" else "has_listens"
            self.available = table.loc[self.rows.track_id, flag].fillna(False).to_numpy(bool)
        self.target = torch.tensor(self.rows.listens.to_numpy(), dtype=torch.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sample = self.base[i]
        sample["history"] = self.context[i]
        sample["history_mask"] = self.mask[i]
        if self.base.train_weights is not None:
            sample["weight"] = self.base.train_weights[i].float()
            sample["target"] = self.target[i]
        return sample


def _forward(model, batch, device):
    keys = ("mel", "x_num", "genre_id", "valid_frame_mask", "history", "history_mask")
    inputs = {k: batch[k].to(device, non_blocking=True) for k in keys}
    if device.type == "cuda":
        inputs["mel"] = inputs["mel"].contiguous(memory_format=torch.channels_last)
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed):
        return model(**inputs)


@torch.inference_mode()
def predict(model, data, config, condition, device):
    model.eval()
    outputs = {"prediction": [], "gate_probs": [], "experts": []}
    for batch in DataLoader(data, batch_size=config["batch_size"]):
        values = _forward(model, batch, device)
        for key, parts in outputs.items():
            if values[key] is not None:
                parts.append(values[key].float().cpu().numpy())
    arrays = {k: np.concatenate(v) if v else None for k, v in outputs.items()}
    return prediction_frame(data.rows, condition=condition, seed=config["seed"],
                            history_available=data.available, **arrays)


def save_reports(output, predictions, split):
    metrics = evaluate_predictions(predictions)
    predictions.to_parquet(output / f"{split}-predictions.parquet", index=False)
    prefix = "" if split == "validation" else "test-"
    metrics.to_csv(output / f"{prefix}metrics.csv", index=False)
    if "mean_p_low" in metrics:
        by_band = metrics[metrics.group.isin(["low", "mid", "high"])]
        by_band.to_csv(output / f"{prefix}gate-metrics.csv", index=False)
    return metrics


def _training_step(batch, model, optimizer, cfg, device):
    if cfg['genre_dropout']:
        drop = torch.rand(len(batch['genre_id'])) < cfg['genre_dropout']
        batch['genre_id'][drop] = 0
    optimizer.zero_grad(set_to_none=True)
    out = _forward(model, batch, device)
    terms = regression_loss(out, batch["target"].to(device), batch["stanine_grade"].to(device),
                            objective=cfg["objective"], gate_weight=cfg["gate_weight"],
                            expert_weight=cfg["expert_weight"], tweedie_power=cfg["tweedie_power"])
    weights = batch["weight"].to(device)
    losses = {name: (weights * value).sum() / weights.sum() for name, value in terms.items()}
    losses["loss"].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg["gradient_clip"], error_if_nonfinite=True)
    optimizer.step()
    return {k: float(v.detach()) for k, v in losses.items()}


def _checkpoint(output, signature, model, optimizer, rng, stopper, log, best, device):
    state = dict(signature=signature, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                 stopping=vars(stopper), log=log, best=best)
    temporary = output / "last.pt.tmp"
    torch.save(state, temporary)
    temporary.replace(output / "last.pt")


def train(config, output, device, *, resume_from=None):
    cfg, output = dict(config), Path(output)
    seed, epochs, schedule = cfg["seed"], cfg["epochs"], cfg["schedule"]
    phases = stages(schedule, epochs, cfg["large_fraction"])
    stopper = EarlyStopping(**cfg["early_stopping"])
    if cfg["batch_size"] < 2 or cfg["draws_per_epoch"] < 2 or not 0 <= cfg["genre_dropout"] < 1:
        raise ValueError("Invalid sampling parameters")
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    dataset = Path(cfg["dataset"])
    frame, names = load_frame(dataset)
    training = frame.loc[frame.split == "training"].reset_index(drop=True)
    valid = frame.loc[frame.split == "validation"].reset_index(drop=True)
    table = read_history(cfg.get("history"), cfg["history_mode"])
    population = training.loc[is_medium(training)] if schedule == "D1" else training
    stats = fit_history(population, table, cfg["history_mode"])
    train_data = FusionRows(training, cfg, table, stats)
    valid_data = FusionRows(valid, cfg, table, stats)
    model_args = dict(n_genres=train_data.base.n_genres, head=cfg["head"], history_dim=len(stats["names"]))
    model = ArtistMoE(**model_args).to(device)
    if device.type == "cuda":
        model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    condition = "-".join((schedule, cfg["head"], cfg["history_mode"], cfg["objective"]))
    warmup = phases[0][1] if schedule == "D2" else 0
    checkpoints = list(range(warmup + 1, epochs + 1))
    protocol = dict(config=cfg, condition=condition, phases=phases, checkpoints=checkpoints,
                    model_args=model_args, history_stats=stats, device=str(device), torch=str(torch.__version__),
                    dataset_sha256=file_hash(dataset / "dataset.json"), names_sha256=object_hash(names),
                    manifest_sha256=file_hash(dataset / "manifest.parquet"),
                    history_sha256=file_hash(cfg["history"]) if table is not None else None,
                    selection="minimum unweighted full validation RMSE-log after pretraining, earliest tie")
    output.mkdir(parents=True, exist_ok=False)
    signature = object_hash(protocol)
    if resume_from:
        protocol["resumed_from"] = str(resume_from)
    write_json(output / "protocol.json", protocol)
    frame.groupby(["split", "source"], observed=True).size().rename("n").to_csv(output / "split-summary.csv")
    start = time.monotonic()
    step, log, best_predictions = 0, [], None
    stop, best, phase_end = False, None, 0
    if resume_from:
        state = torch.load(Path(resume_from) / "last.pt", map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError("Resume requires the same configuration, data, torch version and device")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        stopper = EarlyStopping(**state["stopping"])
        stop = stopper.waited >= stopper.patience
        log, best = state["log"], state["best"]
        step = log[-1]["step"]
        start -= log[-1]["elapsed_seconds"]
    for source, duration in phases:
        phase_end += duration
        if stop or len(log) >= phase_end:
            continue
        indices = np.arange(len(training)) if source == "all" else np.flatnonzero(training.source == source)
        print(f"{condition} training {source} ({len(indices)} tracks, max {duration} epochs)", flush=True)
        for _ in range(len(log), phase_end):
            epoch = len(log) + 1
            model.train()
            totals = dict(loss=0., regression=0., gate=0., expert=0.)
            sampler = batches(indices, cfg["draws_per_epoch"], cfg["batch_size"], rng)
            for batch in DataLoader(train_data, batch_sampler=sampler):
                step += 1
                terms = _training_step(batch, model, optimizer, cfg, device)
                for key, value in terms.items():
                    totals[key] += value * len(batch["target"])
            current = predict(model, valid_data, cfg, condition, device)
            medium = current.loc[is_medium(current)]
            mae = float((medium.prediction - medium.listens).abs().mean())
            error = float(np.sqrt(((np.log1p(current.prediction) - np.log1p(current.listens)) ** 2).mean()))
            save, stop = stopper.update(error) if epoch > warmup else (False, False)
            entry = dict(epoch=epoch, step=step, source=source, medium_mae=mae, rmse_log=error,
                         selection_eligible=epoch > warmup, epochs_without_improvement=stopper.waited,
                         early_stop_reference=stopper.reference if epoch > warmup else None,
                         elapsed_seconds=time.monotonic() - start,
                         **{k: v / cfg["draws_per_epoch"] for k, v in totals.items()})
            log.append(entry)
            if save:
                best_predictions = current
                best = dict(model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                            step=step, epoch=epoch, model_args=model_args, history_stats=stats)
            _checkpoint(output, signature, model, optimizer, rng, stopper, log, best, device)
            pd.DataFrame(log).to_csv(output / "training.csv", index=False)
            print(f"{condition} epoch {epoch}/{epochs} RMSE-log {error:.5f} Medium MAE {mae:.2f} "
                  f"wait {stopper.waited}/{stopper.patience} elapsed={entry['elapsed_seconds']:.1f}s", flush=True)
            if stop:
                break
    if best_predictions is None:
        model.load_state_dict(best["model"])
        best_predictions = predict(model, valid_data, cfg, condition, device)
    torch.save(best, output / "model.pt")
    pd.DataFrame(log).to_csv(output / "training.csv", index=False)
    protocol.update(best_step=best["step"], best_epoch=best["epoch"],
                    best_medium_mae=log[best["epoch"] - 1]["medium_mae"], best_rmse_log=stopper.best,
                    completed_epochs=len(log), elapsed_seconds=time.monotonic() - start,
                    stop_reason="patience" if stop else "max_epochs", optimizer_steps=step)
    metrics = save_reports(output, best_predictions, "validation")
    write_json(output / "protocol.json", protocol)
    return metrics
