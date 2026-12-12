"""Controlled, resumable CNN + FT training for FMA cohort comparisons."""

from contextlib import contextmanager
import hashlib
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from .common import file_hash, object_hash, write_json
from .imbalance_inputs import ExperimentInputs
from .models.fusion import FusionRegressor
from .stanine import StanineModel, decode_logits, ordinal_loss
from .training import _write_epoch_checkpoint, regression_loss


def sampling_weights(genres, weighted):
    """Return per-track weights in retained training order."""
    genres = np.asarray(genres, dtype=str)
    if genres.ndim != 1 or not len(genres):
        raise ValueError("Sampling requires a nonempty list of training genres")
    if not weighted:
        return np.ones(len(genres), dtype=np.float64)
    _, inverse, counts = np.unique(genres, return_inverse=True, return_counts=True)
    return 1.0 / np.sqrt(counts[inverse])


def _exposure(tracks, draws):
    artists = pd.to_numeric(tracks.artist_id, errors="coerce")
    frame = tracks.assign(draws=draws, exposed_track=tracks.track_id.where(draws > 0),
                          exposed_artist=artists.where((draws > 0) & (artists > 0)))
    return (frame.groupby("genre", sort=True, as_index=False)
            .agg(draws=("draws", "sum"), unique_tracks=("exposed_track", "nunique"),
                 unique_artists=("exposed_artist", "nunique")).to_dict("records"))


def _model_hash(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        raw = tensor.detach().cpu().contiguous().numpy()
        digest.update(object_hash([name, str(raw.dtype), raw.shape]).encode("ascii"))
        digest.update(raw.tobytes())
    return digest.hexdigest()


@contextmanager
def _training_rng(device):
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    devices = []
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        devices = [torch.cuda.current_device() if device.index is None else device.index]
    try:
        torch.use_deterministic_algorithms(True)
        with torch.random.fork_rng(devices=devices), torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled, benchmark=False, deterministic=True,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _make_model(config, device, task):
    if task == "stanine":
        model = StanineModel(config["n_genres"], "audio", **config["architecture"])
    elif task == "listens":
        model = FusionRegressor(config["n_genres"], **config["architecture"])
    else:
        raise ValueError(f"Unknown imbalance task: {task}")
    return model.to(device, memory_format=torch.channels_last)


def _predict(model, batch, rows, batch_size, task):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            args = batch(rows[start:start+batch_size])
            if task == "listens":
                outputs.append(model(*args).cpu().numpy())
                continue
            scores = model.score(*args)
            logits = model.logits_from_score(scores)
            grade, _ = decode_logits(logits)
            outputs.append(torch.cat([scores[:, None], grade[:, None], logits.sigmoid()], dim=1).cpu().numpy())
    predictions = np.concatenate(outputs)
    if not np.isfinite(predictions).all():
        raise ValueError(f"Nonfinite {task} predictions")
    return predictions


def _log_targets(inputs, rows):
    listens = inputs.manifest.listens.iloc[rows].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(listens).all() or (listens < 0).any():
        raise ValueError("Regression targets require finite, nonnegative listens")
    return np.log1p(listens)


def _read_best(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["selection"]["model_sha256"] != _model_hash(saved["model"]):
        raise ValueError(f"Selected model state changed: {path}")
    return saved


def _validate_training(training, architecture, seed, draws_per_epoch):
    for key, value in {"epochs": training["epochs"], "batch_size": training["batch_size"],
                       "draws_per_epoch": draws_per_epoch}.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("Training seed must be a nonnegative 64-bit integer")
    for key in ("learning_rate", "encoder_learning_rate", "gradient_clip"):
        if not math.isfinite(training[key]) or training[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not 0 <= training["genre_dropout"] <= 1:
        raise ValueError("genre_dropout must be a probability")
    if architecture.get("n_features", 148) != 148 or architecture.get("include_genre", True) is not True:
        raise ValueError("The imbalance experiment uses T148 and the primary genre")
    if "early_stopping" in training:
        rule = training["early_stopping"]
        if not isinstance(rule, dict) or set(rule) != {"patience", "min_delta"}:
            raise ValueError("early_stopping requires patience and min_delta")
        if type(rule["patience"]) is not int or rule["patience"] < 1:
            raise ValueError("early_stopping patience must be a positive integer")
        delta = rule["min_delta"]
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta < 0:
            raise ValueError("early_stopping min_delta must be finite and nonnegative")


def fit_condition(inputs: ExperimentInputs, directory, *, condition, train_ids, common_validation_ids,
                  weighted, seed, draws_per_epoch, architecture, training, experiment_hash, task="stanine",
                  unknown_unseen_genres=False):
    """Fit one cohort and publish its lowest-validation-error checkpoint."""
    if task not in {"stanine", "listens"}:
        raise ValueError(f"Unknown imbalance task: {task}")
    _validate_training(training, architecture, seed, draws_per_epoch)
    train = inputs.rows(train_ids, "training")
    validation = inputs.rows(common_validation_ids, "validation")
    if task == "listens" or "early_stopping" in training:
        if len(validation) != inputs.manifest.split.eq("validation").sum():
            raise ValueError("Checkpoint selection requires the complete original validation split")
    stats, stats_digest = inputs.normalization(train_ids)
    device = inputs.device
    mixed = device.type == "cuda" and torch.cuda.is_bf16_supported()
    config = {
        "schema_version": 1, "experiment_sha256": experiment_hash, "condition": condition, "task": task,
        "source_hashes": inputs.source_hashes, "train_ids_sha256": object_hash(list(train_ids)),
        "common_validation_ids_sha256": object_hash(list(common_validation_ids)), "normalization_sha256": stats_digest,
        "seed": seed, "weighted_sampling": weighted, "draws_per_epoch": draws_per_epoch,
        "training": dict(training), "architecture": dict(architecture), "n_genres": inputs.n_genres,
        "optimizer": "AdamW", "loss": "ordinal_bce" if task == "stanine" else "log_mse",
        "selection": "validation_macro_genre_mae" if task == "stanine" else "validation_rmse_log",
        "runtime": {"torch": str(torch.__version__), "numpy": str(np.__version__), "device": str(device),
                    "train_precision": "bfloat16-mixed" if mixed else "float32",
                    "cpu_threads": torch.get_num_threads() if device.type == "cpu" else None,
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
    }
    if unknown_unseen_genres:
        config["known_genre_ids"] = np.unique(inputs.genres[train]).tolist()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    best_path = directory / "best.pt"
    with FileLock(str(directory / ".lock"), timeout=0):
        if best_path.exists():
            saved = _read_best(best_path)
            if {"task": "stanine", **saved["config"]} != config:
                raise ValueError(f"Completed condition differs from the requested experiment: {directory}")
            for name, digest in saved["artifacts"].items():
                path = directory / name
                if not path.is_file() or file_hash(path) != digest:
                    raise ValueError(f"Completed condition artifact is missing or changed: {path}")
            return best_path
        with _training_rng(device):
            _fit(inputs, directory, best_path, config, list(map(int, train_ids)), train, validation, stats, mixed)
    return best_path


def _fit(inputs, directory, best_path, config, train_ids, train, validation, stats, mixed):
    params = config["training"]
    seed, device = config["seed"], inputs.device
    task = config["task"]
    torch.manual_seed(seed)
    model = _make_model(config, device, task)
    initial_digest = _model_hash(model.state_dict())
    encoders = [*model.audio_encoder.parameters(), *model.tabular_encoder.parameters()]
    encoder_ids = {id(parameter) for parameter in encoders}
    optimizer = torch.optim.AdamW([
        {"params": encoders, "lr": params["encoder_learning_rate"]},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": params["learning_rate"]},
    ], weight_decay=params["weight_decay"])

    batch = inputs.batches(stats, known_genre_ids=config.get("known_genre_ids"))
    if task == "listens":
        labels = torch.as_tensor(_log_targets(inputs, train), device=device, dtype=torch.float32)
        targets = _log_targets(inputs, validation)
        train_column, selection_name = "train_mse_log", "validation RMSE-log"
    else:
        labels = torch.as_tensor(inputs.grades[train], device=device)
        targets = inputs.grades[validation]
        val_genres = inputs.manifest.genre.iloc[validation].to_numpy(dtype=str)
        _, val_groups, val_counts = np.unique(val_genres, return_inverse=True, return_counts=True)
        train_column, selection_name = "training_bce", "validation macro MAE"
    genres = inputs.genres.copy()
    # Use the same dropout assignment for a track across all conditions of a seed.
    original_train = np.flatnonzero(inputs.manifest.split.to_numpy() == "training")
    drop = np.random.default_rng(seed).random(len(original_train)) < params["genre_dropout"]
    genres[original_train[drop]] = 0
    training_genres = torch.as_tensor(genres, device=device)
    tracks = inputs.manifest.iloc[train][["track_id", "artist_id", "genre"]]
    weights = torch.as_tensor(sampling_weights(tracks.genre, config["weighted_sampling"]))
    sampler = torch.Generator().manual_seed(seed)
    recent_path = directory / "recent.pt"
    history, exposure = [], []
    cumulative_draws = np.zeros(len(train), dtype=np.int64)
    best_epoch, best_error, best_model = 0, float("inf"), None
    if recent_path.exists():
        saved = torch.load(recent_path, map_location="cpu", weights_only=True)
        if {"task": "stanine", **saved["config"]} != config or saved["initial_model_sha256"] != initial_digest:
            raise ValueError(f"Recent checkpoint differs from the requested experiment: {recent_path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, exposure = saved["history"], saved["exposure"]
        cumulative_draws = saved["cumulative_draws"].numpy().copy()
        best_epoch, best_error, best_model = saved["best_epoch"], saved["best_error"], saved["best_model"]
        sampler.set_state(saved["sampler_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], device)
        del saved
        print(f"{directory.name} · resumed after epoch {len(history)}", flush=True)

    batch_size, draws = params["batch_size"], config["draws_per_epoch"]
    rule = params.get("early_stopping")
    last_epoch = history[-1] if history else {}
    reference_error = last_epoch.get("early_stop_reference", float("inf"))
    epochs_waited = last_epoch.get("epochs_without_improvement", 0)
    for epoch in range(len(history) + 1, params["epochs"] + 1):
        # This also finalizes a resumed run that already reached its stopping epoch.
        if rule and epochs_waited >= rule["patience"]:
            break
        started = perf_counter()
        model.train()
        total_loss = torch.zeros((), device=device)
        chosen = torch.multinomial(weights, draws, replacement=True, generator=sampler).numpy()
        epoch_draws = np.bincount(chosen, minlength=len(train))
        cumulative_draws += epoch_draws
        exposure.extend({"epoch": epoch, **row} for row in _exposure(tracks, epoch_draws))
        order = train[chosen]
        for start in range(0, draws, batch_size):
            rows = order[start:start+batch_size]
            args = batch(rows, training_genres)
            if mixed:
                args = (args[0].bfloat16(), *args[1:])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
                output = model(*args)
                label = labels[torch.as_tensor(chosen[start:start+batch_size], device=device)]
                if task == "listens":
                    loss = regression_loss(output.float(), label, config["loss"])
                else:
                    loss = ordinal_loss(output, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach() * len(rows)
        predicted = _predict(model, batch, validation, batch_size, task)
        if task == "listens":
            error = float(np.sqrt(np.mean(np.square(predicted - targets))))
        else:
            errors = np.abs(predicted[:, 1] - targets)
            error = float(np.mean(np.bincount(val_groups, weights=errors) / val_counts))
        training_error = float(total_loss.item() / draws)
        if not math.isfinite(error):
            raise ValueError(f"Nonfinite {task} validation error")
        if not math.isfinite(training_error):
            raise ValueError(f"Nonfinite {task} training loss")
        history.append({"epoch": epoch, train_column: training_error,
                        "draws": draws, "optimizer_steps": (draws + batch_size - 1) // batch_size,
                        config["selection"]: error})
        if rule:
            if error < reference_error - rule["min_delta"]:
                reference_error = error
                epochs_waited = 0
            else:
                epochs_waited += 1
            history[-1].update(early_stop_reference=reference_error, epochs_without_improvement=epochs_waited,
                               elapsed_seconds=perf_counter() - started)
        if error < best_error:
            best_epoch, best_error = epoch, error
            best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _write_epoch_checkpoint(recent_path, {
            "config": config, "initial_model_sha256": initial_digest, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "best_epoch": best_epoch, "best_error": best_error,
            "best_model": best_model, "history": history, "exposure": exposure,
            "cumulative_draws": torch.from_numpy(cumulative_draws), "sampler_rng": sampler.get_state(),
            "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        })
        print(f"{directory.name} · epoch {epoch}/{params['epochs']} · {selection_name} {error:.4f} · "
              f"best epoch {best_epoch}", flush=True)

    selection = {"epoch": best_epoch, config["selection"]: best_error,
                 "initial_model_sha256": initial_digest, "model_sha256": _model_hash(best_model)}
    if rule:
        selection.update(completed_epochs=len(history), optimizer_steps=sum(h["optimizer_steps"] for h in history),
                         elapsed_seconds=sum(h["elapsed_seconds"] for h in history),
                         stop_reason="patience" if epochs_waited >= rule["patience"] else "max_epochs")
    write_json(directory / "config.json", config)
    write_json(directory / "selection.json", selection)
    pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
    pd.DataFrame(exposure).to_csv(directory / "exposure.csv", index=False)
    pd.DataFrame(_exposure(tracks, cumulative_draws)).to_csv(directory / "exposure-total.csv", index=False)
    artifacts = {name: file_hash(directory / name) for name in
                 ("config.json", "selection.json", "history.csv", "exposure.csv", "exposure-total.csv")}
    _write_epoch_checkpoint(best_path, {"model": best_model, "config": config, "selection": selection,
                                       "train_ids": train_ids, "artifacts": artifacts})


def predict_condition(inputs: ExperimentInputs, checkpoint, track_ids, *, split):
    """Score the requested original validation or test tracks once, in input order."""
    if split not in {"validation", "test"}:
        raise ValueError("Experiment prediction requires the validation or test split")
    rows = inputs.rows(track_ids, split)
    saved = _read_best(checkpoint)
    config = saved["config"]
    task = config.get("task", "stanine")
    if (config["source_hashes"] != inputs.source_hashes
            or config["train_ids_sha256"] != object_hash(saved["train_ids"])
            or config["n_genres"] != inputs.n_genres):
        raise ValueError(f"Prediction inputs differ from the selected checkpoint: {checkpoint}")
    stats, digest = inputs.normalization(saved["train_ids"])
    if digest != config["normalization_sha256"]:
        raise ValueError(f"Prediction normalization differs from the selected checkpoint: {checkpoint}")
    with _training_rng(inputs.device):
        model = _make_model(config, inputs.device, task)
        model.load_state_dict(saved["model"])
        batch = inputs.batches(stats, known_genre_ids=config.get("known_genre_ids"))
        predicted = _predict(model, batch, rows, config["training"]["batch_size"], task)
    table = inputs.manifest.iloc[rows][["track_id", "artist_id", "genre", "listens"]].reset_index(drop=True)
    table["grade"] = inputs.grades[rows]
    if task == "listens":
        log_listens = predicted.astype(np.float64)
        with np.errstate(over="ignore"):
            listens = np.maximum(0, np.expm1(log_listens))
        if not np.isfinite(listens).all():
            raise ValueError("Nonfinite listen-count predictions after inverse transform")
        table["predicted_log_listens"] = log_listens
        table["predicted_listens"] = listens
        return table
    table["predicted_grade"] = predicted[:, 1].astype(np.int64)
    table["score"] = predicted[:, 0]
    for k in range(1, 9):
        table[f"q{k}"] = predicted[:, k+1]
    return table
