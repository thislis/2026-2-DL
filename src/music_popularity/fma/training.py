"""Reproducible FMA training using train-only, persisted preprocessing."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time

import joblib
import numpy as np
import pandas as pd

from music_popularity.artifacts import artifact_path, load_config, new_directory, write_json


NEURAL_KINDS = {"ft", "cnn", "fusion"}
MODEL_KEYS = {
    "kind", "include_genre", "use_genre", "channels", "d_token", "n_blocks",
    "n_heads", "dropout", "genre_embedding_dim", "head_dim", "n_features",
    "n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs",
    "learning_rate", "num_leaves", "min_child_samples", "subsample",
    "colsample_bytree", "reg_lambda", "shrinkage", "training",
}
TRAINING_DEFAULTS = {
    "epochs": 50, "patience": 8, "batch_size": 16, "learning_rate": 0.001,
    "weight_decay": 0.0001, "gradient_clip": 1.0, "genre_dropout": 0.05,
    "freeze_epochs": 2, "encoder_learning_rate": 0.0001,
    "background_size": 200, "num_workers": 0,
}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class MeanRegressor:
    """Constant prediction in log-listens space."""

    def fit(self, x, y):
        self.mean_ = float(np.mean(y))
        self.n_features_in_ = x.shape[1]
        return self

    def predict(self, x):
        return np.full(len(x), self.mean_, dtype=np.float64)


class GenreMeanRegressor(MeanRegressor):
    """Train-only genre averages shrunk toward the global log average."""

    def __init__(self, n_numeric=148, shrinkage=20.0):
        self.n_numeric = n_numeric
        self.shrinkage = shrinkage

    def fit(self, x, y):
        super().fit(x, y)
        if x.shape[1] <= self.n_numeric:
            raise ValueError("genre-mean requires genre inputs")
        genre = x[:, self.n_numeric:].argmax(axis=1)
        self.means_ = {}
        for index in np.unique(genre):
            values = y[genre == index]
            self.means_[int(index)] = float(
                (values.sum() + self.shrinkage * self.mean_) / (len(values) + self.shrinkage)
            )
        # UNK is a fallback, not a genre with an arbitrary small-sample average.
        self.means_[0] = self.mean_
        return self

    def predict(self, x):
        genre = x[:, self.n_numeric:].argmax(axis=1)
        return np.asarray([self.means_.get(int(g), self.mean_) for g in genre])


class ProcessedDataset:
    """Small tabular arrays in memory; Mel files loaded on demand."""

    def __init__(self, path):
        self.path = Path(path)
        marker = self.path / "features-complete.json"
        self.cache_hashes = {}
        self._verified_cache = set()
        if marker.exists():
            recorded = _json(marker).get("files", {})
            for name in ("acoustic.parquet", "stats.npz", "feature_schema.json", "preprocess.json", "genre_vocab.json"):
                if name not in recorded or _sha256(self.path / name) != recorded[name]:
                    raise ValueError(f"Completed feature resource is missing or changed: {name}")
            self.cache_hashes = {name: checksum for name, checksum in recorded.items() if name.startswith("mel-cache/")}
        self.manifest = pd.read_parquet(self.path / "manifest.parquet")
        if "track_id" not in self.manifest:
            self.manifest = self.manifest.reset_index()
        required = {"track_id", "split", "genre", "log_listens"}
        if not required.issubset(self.manifest):
            raise ValueError(f"Manifest missing columns: {sorted(required - set(self.manifest))}")
        if self.manifest.track_id.duplicated().any():
            raise ValueError("Manifest track_id must be unique")
        if not set(self.manifest.split).issubset({"training", "validation", "test"}):
            raise ValueError("Official split names must be training/validation/test")
        self.manifest = self.manifest.reset_index(drop=True)
        self.schema = _json(self.path / "feature_schema.json")
        self.names = self.schema["names"]
        if len(self.names) != 148 or len(set(self.names)) != 148:
            raise ValueError("T148 schema must contain 148 unique ordered feature names")
        acoustic = pd.read_parquet(self.path / "acoustic.parquet")
        if "track_id" in acoustic:
            acoustic = acoustic.set_index("track_id")
        if acoustic.index.has_duplicates:
            raise ValueError("Acoustic track_id must be unique")
        if set(acoustic.index) != set(self.manifest.track_id):
            raise ValueError("Acoustic and manifest IDs differ; regenerate a common cohort")
        if set(acoustic.columns) != set(self.names):
            raise ValueError("Acoustic feature columns differ from the T148 schema")
        raw = acoustic.loc[self.manifest.track_id, self.names].to_numpy(dtype=np.float64)
        with np.load(self.path / "stats.npz", allow_pickle=False) as data:
            self.stats = {name: data[name].copy() for name in data.files}
        for name in ("numeric_median", "numeric_mean", "numeric_std"):
            if self.stats[name].shape != (148,) or not np.isfinite(self.stats[name]).all():
                raise ValueError(f"Invalid train statistic: {name}")
        for name in ("mel_mean", "mel_std"):
            if self.stats[name].shape != (128,) or not np.isfinite(self.stats[name]).all():
                raise ValueError(f"Invalid train statistic: {name}")
        if np.any(self.stats["numeric_std"] <= 0) or np.any(self.stats["mel_std"] <= 0):
            raise ValueError("Preprocessing standard deviations must be positive")
        raw = np.where(np.isfinite(raw), raw, self.stats["numeric_median"])
        self.numeric = ((raw - self.stats["numeric_mean"]) / self.stats["numeric_std"]).astype(np.float32)
        self.vocab = _json(self.path / "genre_vocab.json")
        if not isinstance(self.vocab, dict) or sorted(self.vocab.values()) != list(range(len(self.vocab))):
            raise ValueError("Genre vocabulary must map labels to consecutive IDs including UNK=0")
        self.n_genres = len(self.vocab)
        self.genres = np.asarray([self.vocab.get(str(g), 0) for g in self.manifest.genre], dtype=np.int64)
        self.targets = self.manifest.log_listens.to_numpy(dtype=np.float32)
        if not np.isfinite(self.targets).all() or np.any(self.targets < 0):
            raise ValueError("Targets must be finite nonnegative log1p(listens)")
        self.preprocess = _json(self.path / "preprocess.json")

    def indices(self, split):
        indices = np.flatnonzero(self.manifest.split.to_numpy() == split)
        if not len(indices):
            raise ValueError(f"No tracks in split: {split}")
        return indices

    def mel(self, index):
        track_id = self.manifest.iloc[int(index)].track_id
        cache_name = f"mel-cache/{track_id}.npz"
        if self.cache_hashes and cache_name not in self._verified_cache:
            if cache_name not in self.cache_hashes or _sha256(self.path / cache_name) != self.cache_hashes[cache_name]:
                raise ValueError(f"Completed Mel cache changed: {track_id}")
            self._verified_cache.add(cache_name)
        with np.load(self.path / cache_name, allow_pickle=False) as data:
            raw = data["mel"].astype(np.float16).astype(np.float32)
            mask = data["valid_frame_mask"].astype(bool)
        if raw.ndim != 2 or raw.shape[0] != 128 or mask.shape != (raw.shape[1],):
            raise ValueError(f"Invalid Mel or mask shape for {track_id}")
        if not mask.any() or not np.isfinite(raw).all():
            raise ValueError(f"Nonfinite or empty Mel for {track_id}")
        mean = np.asarray(self.stats["mel_mean"]).reshape(128, 1)
        std = np.asarray(self.stats["mel_std"]).reshape(128, 1)
        normalized = ((raw - mean) / std).astype(np.float32)
        return normalized[None, :, :], mask


class _TorchDataset:
    def __init__(self, data, indices, genres, use_mel):
        self.data, self.indices, self.genres, self.use_mel = data, indices, genres, use_mel

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        if self.use_mel:
            mel, mask = self.data.mel(index)
        else:
            mel, mask = np.zeros((1, 128, 8), np.float32), np.ones(8, bool)
        return mel, self.data.numeric[index], self.genres[index], mask, self.data.targets[index]


def _settings(config):
    settings = load_config(config) if isinstance(config, (str, Path)) else copy.deepcopy(config)
    unknown = set(settings) - MODEL_KEYS
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    if settings.get("kind") not in NEURAL_KINDS | {"rf", "lightgbm", "mean", "genre-mean"}:
        raise ValueError("Unsupported FMA model kind")
    training = dict(TRAINING_DEFAULTS)
    supplied = dict(settings.pop("training", {}))
    loss_name = supplied.pop("loss", "log_mse")
    if loss_name not in ("log_mse", "count_mae") or (loss_name == "count_mae" and settings["kind"] not in NEURAL_KINDS):
        raise ValueError("count_mae is supported for neural regressors; default loss is log_mse")
    if set(supplied) - set(training):
        raise ValueError(f"Unknown training settings: {sorted(set(supplied) - set(training))}")
    training.update(supplied)
    if loss_name == "count_mae":
        training["loss"] = loss_name
    settings.setdefault("include_genre", settings.pop("use_genre", True))
    settings.setdefault("n_features", 148)
    if settings["n_features"] != 148:
        raise ValueError("This version trains only the validated T148 representation")
    for key in ("epochs", "patience", "batch_size", "background_size"):
        if isinstance(training[key], bool) or not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= training["genre_dropout"] < 1:
        raise ValueError("genre_dropout must be in [0, 1)")
    if training["learning_rate"] <= 0 or training["encoder_learning_rate"] <= 0:
        raise ValueError("Learning rates must be positive")
    if training["freeze_epochs"] < 0 or training["num_workers"] < 0 or training["weight_decay"] < 0:
        raise ValueError("Freeze epochs, workers and weight decay must be nonnegative")
    if training["gradient_clip"] <= 0:
        raise ValueError("gradient_clip must be positive")
    return settings, training


def _tree_model(config, seed):
    kind = config["kind"]
    if kind == "mean":
        return MeanRegressor()
    if kind == "genre-mean":
        return GenreMeanRegressor(shrinkage=config.get("shrinkage", 20.0))
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        keys = {"n_estimators", "max_depth", "min_samples_leaf", "max_features", "n_jobs"}
        params = {key: config[key] for key in keys if key in config}
        return RandomForestRegressor(random_state=seed, **params)
    from lightgbm import LGBMRegressor
    keys = {"n_estimators", "max_depth", "learning_rate", "num_leaves", "min_child_samples",
            "subsample", "colsample_bytree", "reg_lambda", "n_jobs"}
    params = {key: config[key] for key in keys if key in config}
    return LGBMRegressor(random_state=seed, verbosity=-1, deterministic=True,
                         force_col_wise=True, **params)


def _neural_predictions(model, data, indices, device, batch_size):
    import torch
    from torch.utils.data import DataLoader
    kind = getattr(model, "kind", None)
    # All saved model inputs follow one contract; FT safely ignores the Mel argument.
    loader = DataLoader(_TorchDataset(data, indices, data.genres, kind != "ft"), batch_size=batch_size)
    model.eval()
    result = []
    with torch.inference_mode():
        for mel, numeric, genre, mask, _ in loader:
            prediction = model(mel.to(device), numeric.to(device), genre.to(device), mask.to(device))
            if prediction.shape != (len(numeric),):
                raise ValueError("Model output must have shape [B]")
            result.extend(prediction.cpu().numpy().tolist())
    return np.asarray(result, dtype=np.float64)


def predict_model(model, config, data, indices, device="cpu", batch_size=16):
    if config["kind"] == "blend":
        a = predict_model(model[0], model[1], data, indices, device, batch_size)
        b = predict_model(model[2], model[3], data, indices, device, batch_size)
        return config["weight_ft"] * a + (1 - config["weight_ft"]) * b
    if config["kind"] in NEURAL_KINDS:
        return _neural_predictions(model, data, indices, device, batch_size)
    from .models.trees import tree_input
    x = tree_input(data.numeric[indices], data.genres[indices], data.n_genres,
                   include_genre=config.get("include_genre", True))
    return np.asarray(model.predict(x), dtype=np.float64)


def load_run(run, device="cpu"):
    path = artifact_path("runs", run)
    config = _json(path / "model_config.json")
    metadata = _json(path / "metadata.json")
    if config["kind"] == "blend":
        parts = []
        for source, expected in ((config["ft_run"], "ft"), (config["cnn_run"], "cnn")):
            source_path = artifact_path("runs", source)
            hashes = metadata["source_hashes"][source]
            for name, digest in hashes.items():
                if _sha256(source_path / name) != digest:
                    raise ValueError(f"Blend source changed: {source}/{name}")
            source_model, source_config, _ = load_run(source, device)
            if source_config["kind"] != expected:
                raise ValueError("Blend source model kinds must be ft and cnn")
            parts.extend([source_model, source_config])
        return parts, config, metadata
    if config["kind"] in NEURAL_KINDS:
        import torch
        from .models import build_model
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable; select --device cpu")
        model = build_model(config, config["n_genres"])
        model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
        model.to(device).eval()
        model.kind = config["kind"]
    else:
        model = joblib.load(path / "model.joblib")
    return model, config, metadata


def _write_epoch_checkpoint(path, state):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp")
    temporary = Path(output.name)
    try:
        with output:
            torch.save(state, output)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def regression_loss(prediction, target, loss_name, count_scale=1.0):
    import torch
    if loss_name == "log_mse":
        return torch.nn.functional.mse_loss(prediction, target)
    if loss_name == "count_mae":
        # A constant train-only scale preserves the MAE optimum. An unclipped
        # inverse keeps the gradient for initially negative log predictions.
        return torch.nn.functional.l1_loss(prediction.expm1(), target.expm1()) / count_scale
    raise ValueError(f"Unknown regression loss: {loss_name}")


def _fit_neural(config, settings, data, train_indices, valid_indices, genres, seed, device,
                init_ft_run, init_cnn_run, checkpoint=None):
    import torch
    from torch.utils.data import DataLoader
    from .models import build_model

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; select --device cpu")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model = build_model(config, data.n_genres).to(device)
    model.kind = config["kind"]
    encoders = []
    if config["kind"] == "fusion":
        if bool(init_ft_run) != bool(init_cnn_run):
            raise ValueError("Fusion warm start requires both --init-ft-run and --init-cnn-run")
        if init_ft_run:
            for source_run, expected, attr in ((init_ft_run, "ft", "tabular_encoder"),
                                               (init_cnn_run, "cnn", "audio_encoder")):
                source, source_config, metadata = load_run(source_run, "cpu")
                if source_config["kind"] != expected or metadata["dataset_sha256"] != _sha256(data.path / "manifest.parquet"):
                    raise ValueError("Warm-start model kind or dataset cohort differs")
                for name, digest in metadata.get("resource_hashes", {}).items():
                    if _sha256(data.path / name) != digest:
                        raise ValueError(f"Warm-start preprocessing differs: {name}")
                getattr(model, attr).load_state_dict(getattr(source, attr).state_dict())
        encoders = [model.audio_encoder, model.tabular_encoder]
    elif init_ft_run or init_cnn_run:
        raise ValueError("Warm-start runs are only supported for fusion")
    encoder_ids = {id(p) for encoder in encoders for p in encoder.parameters()}
    groups = [{"params": [p for p in model.parameters() if id(p) not in encoder_ids],
               "lr": settings["learning_rate"]}]
    if encoders:
        groups.append({"params": [p for p in model.parameters() if id(p) in encoder_ids],
                       "lr": settings["encoder_learning_rate"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=settings["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(_TorchDataset(data, train_indices, genres, config["kind"] != "ft"),
                        batch_size=settings["batch_size"], shuffle=True, generator=generator,
                        num_workers=settings["num_workers"])
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    loss_name = settings.get("loss", "log_mse")
    count_scale = max(1.0, np.expm1(data.targets[train_indices].astype(np.float64)).mean()) if loss_name == "count_mae" else 1.0
    train_column = "train_count_mae_scaled" if loss_name == "count_mae" else "train_mse_log"
    history = []
    if checkpoint is not None:
        marker = data.path / "features-complete.json"
        resources = [marker] if marker.is_file() else [data.path / name for name in
                     ("stats.npz", "acoustic.parquet", "feature_schema.json", "preprocess.json", "genre_vocab.json")]
        signature = {"version": 1, "model": config, "settings": settings, "seed": seed, "device": device,
                     "torch": str(torch.__version__), "manifest": _sha256(data.path / "manifest.parquet"),
                     "resources": {p.name: _sha256(p) for p in resources},
                     "partitions": [hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
                                    for a in (train_indices, valid_indices, genres)],
                     "encoders": {run: _sha256(artifact_path("runs", run) / "model.pt")
                                  for run in (init_ft_run, init_cnn_run) if run}}
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["signature"] != signature:
                raise ValueError(f"Checkpoint inputs or settings differ: {checkpoint}")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            history, best_loss, best_state = state["history"], state["best_loss"], state["best_state"]
            best_epoch, stale = state["best_epoch"], state["stale"]
            generator.set_state(state["shuffle_rng"])
            torch.set_rng_state(state["cpu_rng"])
            if device.startswith("cuda"):
                torch.cuda.set_rng_state(state["cuda_rng"], device=device)
            print(f"Restored epoch {len(history)} from {checkpoint}", flush=True)
            del state
    for epoch in range(len(history) + 1, settings["epochs"] + 1):
        if stale >= settings["patience"]:
            break
        started = time.perf_counter()
        model.train()
        frozen = bool(encoders and init_ft_run and epoch <= settings["freeze_epochs"])
        for encoder in encoders:
            encoder.requires_grad_(not frozen)
            if frozen:
                encoder.eval()
        total, count = 0.0, 0
        for mel, numeric, genre, mask, target in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(mel.to(device), numeric.to(device), genre.to(device), mask.to(device))
            target = target.to(device)
            if prediction.shape != target.shape:
                raise ValueError("Model and target shapes must both be [B]")
            loss = regression_loss(prediction, target, loss_name, count_scale)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"])
            optimizer.step()
            total += float(loss.detach()) * len(target)
            count += len(target)
        predictions = _neural_predictions(model, data, valid_indices, device, settings["batch_size"])
        valid_loss = float(np.mean((predictions - data.targets[valid_indices]) ** 2))
        if not np.isfinite(valid_loss):
            raise ValueError("Nonfinite validation loss")
        history.append({"epoch": epoch, train_column: total / count,
                        "validation_rmse_log": valid_loss ** 0.5, "encoders_frozen": frozen,
                        "seconds": time.perf_counter() - started})
        print(f"epoch {epoch}: {train_column}={total/count:.5f}, validation_rmse_log={valid_loss**0.5:.5f}", flush=True)
        if valid_loss < best_loss:
            best_loss, best_epoch, stale = valid_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if checkpoint is not None:
            _write_epoch_checkpoint(checkpoint, {
                "signature": signature, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "history": history, "best_loss": best_loss, "best_state": best_state,
                "best_epoch": best_epoch, "stale": stale, "shuffle_rng": generator.get_state(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.startswith("cuda") else None,
            })
    model.load_state_dict(best_state)
    model.requires_grad_(True).eval()
    return model, history, best_epoch


def train(config, dataset, run, seed=42, device="cpu", init_ft_run=None, init_cnn_run=None):
    """Train one model; validation chooses checkpoints, never the test split."""
    started = time.perf_counter()
    destination = artifact_path("runs", run)
    if destination.exists():
        raise FileExistsError(f"Run exists: {destination}; choose a new run ID")
    settings, fit_settings = _settings(config)
    data = ProcessedDataset(artifact_path("data/processed", dataset))
    train_indices, valid_indices = data.indices("training"), data.indices("validation")
    settings["n_genres"] = data.n_genres
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    train_genres = data.genres.copy()
    dropped = train_indices[rng.random(len(train_indices)) < fit_settings["genre_dropout"]]
    if settings["include_genre"]:
        if fit_settings["genre_dropout"] > 0 and not len(dropped):
            # Small pilots must actually train UNK, rather than export an untouched
            # random embedding despite advertising an unknown-genre input policy.
            dropped = np.asarray([rng.choice(train_indices)], dtype=int)
        train_genres[dropped] = 0
    else:
        dropped = np.empty(0, dtype=int)
    if settings["kind"] in NEURAL_KINDS:
        checkpoint = destination.parent / "checkpoints" / (run + ".pt")
        model, history, best_epoch = _fit_neural(settings, fit_settings, data, train_indices,
                                              valid_indices, train_genres, seed, device,
                                              init_ft_run, init_cnn_run, checkpoint=checkpoint)
    else:
        if init_ft_run or init_cnn_run:
            raise ValueError("Warm-start runs are only supported for fusion")
        from .models.trees import tree_input
        model = _tree_model(settings, seed)
        x = tree_input(data.numeric[train_indices], train_genres[train_indices], data.n_genres,
                       include_genre=settings["include_genre"])
        fit_kwargs = {}
        if settings["kind"] == "lightgbm":
            from lightgbm import early_stopping
            x_valid = tree_input(data.numeric[valid_indices], data.genres[valid_indices], data.n_genres,
                                 include_genre=settings["include_genre"])
            fit_kwargs = {"eval_set": [(x_valid, data.targets[valid_indices])],
                          "callbacks": [early_stopping(fit_settings["patience"], verbose=False)]}
        model.fit(x, data.targets[train_indices], **fit_kwargs)
        history, best_epoch = [], None
    predictions = predict_model(model, settings, data, valid_indices, device, fit_settings["batch_size"])
    from .evaluation import metric_summary, prediction_frame
    metrics = metric_summary(data.targets[valid_indices], predictions)
    resources = ["preprocess.json", "stats.npz", "feature_schema.json", "genre_vocab.json"]
    metadata = {
        "schema_version": 1, "dataset": dataset, "dataset_path": str(data.path.resolve()),
        "dataset_sha256": _sha256(data.path / "manifest.parquet"), "run_id": run,
        "kind": settings["kind"], "seed": seed, "device": device,
        "target": "log1p(track.listens)", "training": fit_settings,
        "best_epoch": best_epoch, "selection_split": "validation",
        "n_training": len(train_indices), "n_validation": len(valid_indices),
        "genre_dropout_count": len(dropped), "genre_dropout_effective_fraction": len(dropped) / len(train_indices),
        "init_ft_run": init_ft_run, "init_cnn_run": init_cnn_run,
        "resource_hashes": {name: _sha256(data.path / name) for name in resources},
        "training_seconds": time.perf_counter() - started,
    }
    provenance = data.path / "provenance.json"
    metadata["data_provenance"] = _json(provenance) if provenance.exists() else {"source": "unspecified"}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        metadata["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    except OSError:
        metadata["git_commit"] = None
    background_indices = np.random.default_rng(seed).choice(
        train_indices, size=min(fit_settings["background_size"], len(train_indices)), replace=False)
    smoke_index = int(train_indices[0])
    smoke_mel, smoke_mask = data.mel(smoke_index)
    smoke_prediction = predict_model(model, settings, data, np.asarray([smoke_index]), device, 1)[0]
    with new_directory(destination) as out:
        for name in resources:
            shutil.copy2(data.path / name, out / name)
        write_json(out / "model_config.json", settings)
        write_json(out / "metadata.json", metadata)
        write_json(out / "metrics-validation.json", metrics)
        prediction_frame(data.manifest.iloc[valid_indices], predictions).to_csv(out / "predictions-validation.csv", index=False)
        train_column = "train_count_mae_scaled" if fit_settings.get("loss") == "count_mae" else "train_mse_log"
        pd.DataFrame(history, columns=["epoch", train_column, "validation_rmse_log", "encoders_frozen", "seconds"]).to_csv(out / "history.csv", index=False)
        if settings["kind"] in NEURAL_KINDS:
            import torch
            torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, out / "model.pt")
        else:
            joblib.dump(model, out / "model.joblib")
        (out / "xai").mkdir()
        np.savez_compressed(out / "xai/background.npz", x_num=data.numeric[background_indices],
                            genre_id=data.genres[background_indices],
                            track_id=data.manifest.iloc[background_indices].track_id.to_numpy(dtype=np.int64))
        np.savez_compressed(out / "smoke_input.npz", mel=smoke_mel, x_num=data.numeric[smoke_index],
                            genre_id=data.genres[smoke_index], valid_frame_mask=smoke_mask)
        write_json(out / "smoke_expected.json", {"predicted_log_listens": float(smoke_prediction)})
    if settings["kind"] in NEURAL_KINDS:
        checkpoint.unlink(missing_ok=True)
    print(f"{destination}: validation RMSE-log={metrics['rmse_log']:.5f}")
    return destination


def blend(ft_run, cnn_run, run, device="cpu", batch_size=16):
    """C2: select a log-prediction blend weight using validation only."""
    from .evaluation import metric_summary, prediction_frame
    started = time.perf_counter()
    destination = artifact_path("runs", run)
    if destination.exists():
        raise FileExistsError(f"Run exists: {destination}")
    ft_model, ft_config, ft_metadata = load_run(ft_run, device)
    cnn_model, cnn_config, cnn_metadata = load_run(cnn_run, device)
    if ft_config["kind"] != "ft" or cnn_config["kind"] != "cnn":
        raise ValueError("C2 requires one FT and one CNN run")
    for key in ("dataset_sha256", "resource_hashes", "seed"):
        if ft_metadata[key] != cnn_metadata[key]:
            raise ValueError(f"C2 source runs differ in {key}")
    if ft_config.get("include_genre", True) != cnn_config.get("include_genre", True):
        raise ValueError("C2 source runs must use the same genre policy")
    data = ProcessedDataset(artifact_path("data/processed", ft_metadata["dataset"]))
    if _sha256(data.path / "manifest.parquet") != ft_metadata["dataset_sha256"]:
        raise ValueError("C2 dataset changed since source training")
    for name, digest in ft_metadata["resource_hashes"].items():
        if _sha256(data.path / name) != digest:
            raise ValueError(f"C2 preprocessing differs: {name}")
    indices = data.indices("validation")
    a = predict_model(ft_model, ft_config, data, indices, device, batch_size)
    b = predict_model(cnn_model, cnn_config, data, indices, device, batch_size)
    candidates = []
    for weight in np.linspace(0, 1, 11):
        score = float(np.sqrt(np.mean((weight * a + (1 - weight) * b - data.targets[indices]) ** 2)))
        candidates.append({"weight_ft": float(weight), "rmse_log": score})
    best = min(candidates, key=lambda item: item["rmse_log"])
    config = {"kind": "blend", "ft_run": ft_run, "cnn_run": cnn_run,
              "weight_ft": best["weight_ft"], "n_genres": data.n_genres,
              "n_features": 148, "include_genre": ft_config.get("include_genre", True)}
    prediction = best["weight_ft"] * a + (1 - best["weight_ft"]) * b
    metadata = dict(ft_metadata)
    metadata.update(run_id=run, kind="blend", selection_split="validation",
                    source_hashes={source: {name: _sha256(artifact_path("runs", source) / name)
                                            for name in ("model.pt", "model_config.json", "metadata.json")}
                                   for source in (ft_run, cnn_run)},
                    blend_grid=candidates, upload_supported=False, best_epoch=None, training={},
                    training_seconds=0.0, selection_seconds=time.perf_counter() - started)
    with new_directory(destination) as out:
        for name in ft_metadata["resource_hashes"]:
            shutil.copy2(data.path / name, out / name)
        write_json(out / "model_config.json", config)
        write_json(out / "metadata.json", metadata)
        write_json(out / "metrics-validation.json", metric_summary(data.targets[indices], prediction))
        prediction_frame(data.manifest.iloc[indices], prediction).to_csv(out / "predictions-validation.csv", index=False)
    print(f"{destination}: weight_ft={best['weight_ft']:.1f}, validation RMSE-log={best['rmse_log']:.5f}")
    return destination
