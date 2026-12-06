"""Track-level evaluation and artist-cluster paired comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from music_popularity.artifacts import artifact_path, new_directory, write_json


def metric_summary(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=np.float64), np.asarray(predicted, dtype=np.float64)
    if actual.ndim != 1 or actual.shape != predicted.shape or not len(actual):
        raise ValueError("Metrics require matching, nonempty 1-D predictions and targets")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Metrics cannot silently drop nonfinite predictions")
    errors = predicted - actual
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1 - np.sum(errors ** 2) / denominator) if len(actual) >= 2 and denominator > 0 else None
    if len(actual) >= 2 and np.ptp(actual) > 0 and np.ptp(predicted) > 0:
        from scipy.stats import spearmanr
        spearman = float(spearmanr(actual, predicted).statistic)
    else:
        spearman = None
    with np.errstate(over="ignore", invalid="ignore"):
        predicted_count = np.maximum(0, np.expm1(predicted))
        actual_count = np.expm1(actual)
        count_errors = np.abs(predicted_count - actual_count)
    return {
        "n_tracks": len(actual), "rmse_log": float(np.sqrt(np.mean(errors ** 2))),
        "mae_log": float(np.mean(np.abs(errors))), "r2_log": r2, "spearman": spearman,
        "mae_count": float(np.mean(count_errors)) if np.isfinite(count_errors).all() else None,
        "count_metric_status": "ok" if np.isfinite(count_errors).all() else "inverse_transform_overflow",
    }


def _artist_groups(frame):
    if "artist_id" not in frame:
        return np.asarray([f"unknown_track_{track}" for track in frame.track_id], dtype=str)
    result = []
    for track, artist in zip(frame.track_id, frame.artist_id):
        missing = pd.isna(artist) or str(artist).strip().lower() in {"", "0", "0.0", "-1", "-1.0", "unknown", "none", "nan"}
        result.append(f"unknown_track_{track}" if missing else f"artist_{artist}")
    return np.asarray(result, dtype=str)


def prediction_frame(manifest, predicted):
    frame = manifest.reset_index(drop=True).copy()
    predicted = np.asarray(predicted, dtype=np.float64)
    if predicted.shape != (len(frame),) or not np.isfinite(predicted).all():
        raise ValueError("Predictions must match every manifest row and be finite")
    result = pd.DataFrame({
        "track_id": frame.track_id, "genre": frame.genre,
        "artist_id": frame.artist_id if "artist_id" in frame else None,
        "actual_log_listens": frame.log_listens,
        "predicted_log_listens": predicted,
        "residual_log": predicted - frame.log_listens,
    })
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.maximum(0, np.expm1(predicted))
        actual = np.expm1(frame.log_listens.to_numpy(dtype=np.float64))
    result["predicted_count"] = np.where(np.isfinite(values), values, np.nan)
    result["actual_count"] = np.where(np.isfinite(actual), actual, np.nan)
    result["artist_group"] = _artist_groups(frame)
    return result


def genre_metrics(frame):
    rows = []
    for genre, subset in frame.groupby("genre", dropna=False, sort=True):
        row = metric_summary(subset.actual_log_listens, subset.predicted_log_listens)
        row.update(genre=str(genre), n_artists=int(subset.artist_group.nunique()))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_artist_bootstrap(actual, predictions_a, predictions_b, groups, repeats=1000, seed=42):
    """CI for mean seed-wise RMSE(A)-RMSE(B), never an ensemble RMSE."""
    if not isinstance(repeats, int) or repeats < 1:
        raise ValueError("bootstrap repeats must be a positive integer")
    actual = np.asarray(actual, dtype=np.float64)
    a, b = np.atleast_2d(predictions_a).astype(float), np.atleast_2d(predictions_b).astype(float)
    groups = np.asarray(groups, dtype=str)
    if a.shape != b.shape or a.shape[1] != len(actual) or groups.shape != actual.shape:
        raise ValueError("Paired comparison requires identical tracks and matched seeds")
    if not len(actual) or not np.isfinite(actual).all() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Bootstrap inputs must be finite and nonempty")
    unique = np.unique(groups)
    cluster_indices = [np.flatnonzero(groups == group) for group in unique]
    def difference(indices):
        rmse_a = np.sqrt(np.mean((a[:, indices] - actual[indices]) ** 2, axis=1))
        rmse_b = np.sqrt(np.mean((b[:, indices] - actual[indices]) ** 2, axis=1))
        return float(np.mean(rmse_a - rmse_b))
    point = difference(np.arange(len(actual)))
    if len(unique) < 2:
        return {"mean_seed_rmse_difference": point, "ci95": None, "status": "fewer_than_two_artist_groups",
                "n_artists": len(unique), "n_seeds": a.shape[0]}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        chosen = rng.integers(0, len(unique), size=len(unique))
        indices = np.concatenate([cluster_indices[i] for i in chosen])
        values.append(difference(indices))
    return {"mean_seed_rmse_difference": point,
            "ci95": np.quantile(values, [0.025, 0.975]).tolist(),
            "status": "ok", "n_artists": len(unique), "n_seeds": a.shape[0],
            "repeats": repeats, "seed": seed, "unit": "RMSE-log A minus B"}


def _single(run, split, device, batch_size):
    from .training import ProcessedDataset, load_run, predict_model
    model, config, metadata = load_run(run, device)
    path = artifact_path("data/processed", metadata["dataset"])
    if not path.exists():
        path = Path(metadata["dataset_path"])
    data = ProcessedDataset(path)
    with (path / "manifest.parquet").open("rb") as handle:
        fingerprint = hashlib.file_digest(handle, "sha256").hexdigest()
    if fingerprint != metadata["dataset_sha256"]:
        raise ValueError("Dataset changed since training; refusing incomparable evaluation")
    for name, expected in metadata.get("resource_hashes", {}).items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                raise ValueError(f"Preprocessing resource changed since training: {name}")
    indices = data.indices(split)
    predictions = predict_model(model, config, data, indices, device, batch_size)
    frame = prediction_frame(data.manifest.iloc[indices], predictions)
    metrics = metric_summary(frame.actual_log_listens, frame.predicted_log_listens)
    by_genre = genre_metrics(frame)
    metrics.update({"run_id": run, "split": split, "kind": config["kind"], "seed": metadata["seed"],
                    "n_artists": int(frame.artist_group.nunique()),
                    "macro_genre_mae_log": float(by_genre.mae_log.mean()),
                    "unknown_artist_tracks": int(frame.artist_group.str.startswith("unknown_track_").sum()),
                    "dataset_sha256": fingerprint, "input_feature_set": "T148", "input_columns": data.names,
                    "split_procedure": "FMA official artist-separated split after common cohort QA"})
    destination = artifact_path("runs", run)
    write_json(destination / f"metrics-{split}.json", metrics)
    frame.to_csv(destination / f"predictions-{split}.csv", index=False)
    by_genre.to_csv(destination / f"metrics-by-genre-{split}.csv", index=False)
    return metrics, frame, config


def evaluate(run=None, split="validation", runs=None, device="cpu", batch_size=16,
             bootstrap_repeats=1000, seed=42, output=None):
    """Evaluate one run or compare matched model runs with paired artist bootstrap."""
    if split not in {"training", "validation", "test"}:
        raise ValueError("split must be training, validation or test")
    if bool(run) == bool(runs):
        raise ValueError("Specify exactly one of run or runs")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if run:
        metrics, _, _ = _single(run, split, device, batch_size)
        print(f"{run} {split}: RMSE-log={metrics['rmse_log']:.5f}")
        return metrics
    run_ids = list(runs)
    if len(run_ids) < 2 or len(set(run_ids)) != len(run_ids):
        raise ValueError("Comparison needs at least two distinct runs")
    frames, summaries, groups = {}, [], {}
    reference = None
    for identifier in run_ids:
        metrics, frame, config = _single(identifier, split, device, batch_size)
        frame = frame.sort_values("track_id").reset_index(drop=True)
        if reference is None:
            reference = frame
        else:
            columns = ["track_id", "genre", "actual_log_listens", "artist_group"]
            if not reference[columns].equals(frame[columns]):
                raise ValueError("All compared runs must have identical tracks, labels and artist groups")
        frames[identifier] = frame
        summaries.append(metrics)
        run_metadata = json.loads((artifact_path("runs", identifier) / "metadata.json").read_text(encoding="utf-8"))
        group_config = {"model": dict(config), "training": run_metadata.get("training", {})}
        if config["kind"] == "blend":
            # Weight is selected independently per seed; source run IDs are not architectures.
            group_config = {"kind": "blend", "source_configs": []}
            for source in (config["ft_run"], config["cnn_run"]):
                source_path = artifact_path("runs", source) / "model_config.json"
                source_metadata = json.loads((source_path.parent / "metadata.json").read_text(encoding="utf-8"))
                group_config["source_configs"].append({"model": json.loads(source_path.read_text(encoding="utf-8")),
                                                       "training": source_metadata.get("training", {})})
        config_key = hashlib.sha256(json.dumps(group_config, sort_keys=True).encode()).hexdigest()[:12]
        group = groups.setdefault(f"{config['kind']}-{config_key}", {})
        if metrics["seed"] in group:
            raise ValueError("Duplicate seed for one model configuration")
        group[metrics["seed"]] = identifier
    comparisons = []
    keys = list(groups)
    for i, key_a in enumerate(keys):
        for key_b in keys[i + 1:]:
            mapping_a, mapping_b = groups[key_a], groups[key_b]
            if set(mapping_a) != set(mapping_b):
                comparisons.append({"model_a": key_a, "model_b": key_b, "status": "unmatched_seed_sets"})
                continue
            ordered_seeds = sorted(mapping_a)
            a = np.stack([frames[mapping_a[s]].predicted_log_listens.to_numpy() for s in ordered_seeds])
            b = np.stack([frames[mapping_b[s]].predicted_log_listens.to_numpy() for s in ordered_seeds])
            comparison = paired_artist_bootstrap(reference.actual_log_listens, a, b, reference.artist_group,
                                                  bootstrap_repeats, seed)
            comparison.update(model_a=key_a, model_b=key_b, training_seeds=ordered_seeds)
            comparisons.append(comparison)
    repeated = []
    for group, mapping in groups.items():
        rows = [summary for summary in summaries if summary["run_id"] in mapping.values()]
        scores = np.asarray([row["rmse_log"] for row in rows])
        repeated.append({"model": group, "n_seeds": len(scores), "rmse_log_mean": float(scores.mean()),
                         "rmse_log_std": float(scores.std(ddof=1)) if len(scores) > 1 else None,
                         "runs": list(mapping.values())})
    destination = Path(output) if output else Path("runs") / f"comparison-{split}-{time.time_ns()}"
    with new_directory(destination) as out:
        write_json(out / "comparisons.json", {"split": split, "models": repeated, "paired_comparisons": comparisons})
        pd.DataFrame([{key: value for key, value in summary.items() if key != "input_columns"}
                      for summary in summaries]).to_csv(out / "metrics.csv", index=False)
    print(destination)
    return destination
