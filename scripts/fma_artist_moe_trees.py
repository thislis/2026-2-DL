"""Pair D0 and D1 LightGBM losses on the fixed normalized-v2.5 validation set."""

import argparse
from inspect import signature
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from music_popularity.fma.artist_moe_data import (
    evaluate_predictions, history_arrays, is_medium, load_frame, prediction_frame,
)
from music_popularity.fma.common import file_hash, new_directory, object_hash, write_json


PARAMS = dict(n_estimators=96, learning_rate=0.05, num_leaves=31, min_child_samples=30,
              force_col_wise=True, n_jobs=4, verbosity=-1)
OBJECTIVES = {"log_mse": "regression", "l1": "regression_l1", "poisson": "poisson",
              "tweedie": "tweedie", "lds": "regression"}
LDS = dict(bin_width=0.25, sigma_bins=1.0, max_multiplier=2.0)
EARLY_STOP = dict(patience=7, min_delta=0.001)


def lds_weights(counts, genre_weights, *, bin_width, sigma_bins, max_multiplier):
    """Build the additional log-label weighting only from the current training rows."""
    bins = np.floor(np.log1p(counts) / bin_width).astype(np.int64)
    frequencies = np.bincount(bins).astype(float)
    smoothed = gaussian_filter1d(frequencies, sigma_bins, mode="constant", truncate=3)
    factor = smoothed[bins] ** -0.5
    factor = np.minimum(factor / factor.mean(), max_multiplier)
    weights = genre_weights * factor
    return weights / weights.mean()


def encode(rows, names, genres, history, mask, history_names):
    genre = pd.Series(pd.Categorical(rows.genre, categories=genres), index=rows.index)
    columns = [rows[names].astype(np.float32),
               pd.get_dummies(genre, prefix="genre", dtype=np.float32)]
    if history_names:
        columns += [pd.DataFrame(history, index=rows.index, columns=history_names),
                    pd.DataFrame(mask, index=rows.index,
                                 columns=[f"observed_{n}" for n in history_names])]
    return pd.concat(columns, axis=1, verify_integrity=True)


class ValidationStop:
    """Use min_delta for patience only, retaining even slight new minima."""
    order = 30

    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.reference = self.best = float("inf")
        self.reference_iteration = self.best_iteration = 0
        self.stopped_early = False

    def __call__(self, env):
        (result,) = env.evaluation_result_list
        score = float(result[2])
        if result[1] != "rmse_log" or not np.isfinite(score):
            raise ValueError("Expected finite validation RMSE-log")
        self.iterations = env.iteration + 1
        if score < self.best:
            self.best = score
            self.best_iteration = self.iterations
            self.best_scores = [result]
        if score < self.reference - self.min_delta:
            self.reference = score
            self.reference_iteration = self.iterations
        if self.iterations - self.reference_iteration >= self.patience and self.iterations < env.end_iteration:
            self.stopped_early = True
            # LightGBM's callback takes a zero-based index. Prediction takes a tree count.
            raise lgb.callback.EarlyStopException(self.best_iteration - 1, self.best_scores)


def fit_predict(train, x_train, x_valid, objective, seed, valid_counts):
    counts = train.listens.to_numpy(dtype=np.float64)
    weights = train.train_weight.to_numpy(dtype=np.float64)
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Training weights must be finite and positive")
    if objective == "lds":
        weights = lds_weights(counts, weights, **LDS)
    use_log = objective in ("log_mse", "lds")
    labels = np.log1p(valid_counts) if use_log else valid_counts

    def rmse_log(y_true, prediction):
        pred = np.maximum(0.0, prediction)
        errors = pred - y_true if use_log else np.log1p(pred) - np.log1p(y_true)
        return "rmse_log", float(np.sqrt(np.mean(errors ** 2))), False

    stop = ValidationStop(**EARLY_STOP)
    options = {"tweedie_variance_power": 1.5} if objective == "tweedie" else {}
    model = lgb.LGBMRegressor(**PARAMS, **options, random_state=seed, objective=OBJECTIVES[objective],
                              metric="None")
    # LightGBM 4.5 and 4.6 expose only eval_set.
    evaluation = (dict(eval_X=x_valid, eval_y=labels) if "eval_X" in signature(model.fit).parameters
                  else dict(eval_set=[(x_valid, labels)]))
    model.fit(x_train, np.log1p(counts) if use_log else counts, sample_weight=weights,
              **evaluation, eval_metric=rmse_log, callbacks=[stop])
    value = model.predict(x_valid, num_iteration=stop.best_iteration)
    details = dict(best_iteration=stop.best_iteration, best_rmse_log=stop.best,
                   iterations_run=stop.iterations, stopped_early=stop.stopped_early,
                   stop_reason="patience" if stop.stopped_early else "max_trees")
    return np.maximum(0.0, np.expm1(value) if use_log else value), details


def observed(valid, mask, path, mode):
    if path is None:
        return None
    if mode == "counts":
        return mask.any(axis=1)
    flag = "has_history" if mode == "none" else "has_listens"
    table = pd.read_parquet(path, columns=["track_id", flag]).set_index("track_id", verify_integrity=True)
    return table[flag].reindex(valid.track_id).eq(1).fillna(False).to_numpy(dtype=bool)


def run(args):
    with new_directory(args.output) as output:
        frame, names = load_frame(args.dataset, include_test=False)
        mixed = frame.loc[frame.split == "training"]
        valid = frame.loc[frame.split == "validation"]
        genres = sorted(mixed.genre.unique())
        predictions, settings, stopping = [], {}, {}
        valid_counts = valid.listens.to_numpy(dtype=np.float64)
        for source in args.sources:
            train = mixed if source == "D0" else mixed.loc[is_medium(mixed)]
            h_train, m_train, h_valid, m_valid, h_names = history_arrays(
                train, valid, args.history, args.history_mode)
            x_train = encode(train, names, genres, h_train, m_train, h_names)
            x_valid = encode(valid, names, genres, h_valid, m_valid, h_names)
            available = observed(valid, m_valid, args.history, args.history_mode)
            settings[source] = {"n_training": len(train), "training_ids": object_hash(train.track_id.tolist()),
                                "features": x_train.columns.tolist()}
            for objective in args.objectives:
                condition = f"{source}-{objective}-{args.history_mode}"
                print(f"{condition}: {len(train)} training / {len(valid)} validation", flush=True)
                value, stopping[condition] = fit_predict(train, x_train, x_valid, objective, args.seed, valid_counts)
                predictions.append(prediction_frame(valid, value, condition, args.seed,
                                                    history_available=available))

        result = pd.concat(predictions, ignore_index=True)
        metrics = evaluate_predictions(result)
        result.to_parquet(output / "validation-predictions.parquet", index=False)
        metrics.to_csv(output / "metrics.csv", index=False)
        frame.groupby(["split", "source"], observed=True).size().rename("n").to_csv(
            output / "split-summary.csv")
        write_json(output / "protocol.json", {
            "dataset": args.dataset, "manifest_sha256": file_hash(args.dataset / "manifest.parquet"),
            "n_validation": len(valid), "validation_ids": object_hash(valid.track_id.tolist()),
            "training": settings, "seed": args.seed, "lightgbm": lgb.__version__, "params": PARAMS,
            "early_stopping": {**EARLY_STOP, "max_trees": PARAMS["n_estimators"],
                               "metric": "rmse_log", "group": "all validation",
                               "selection": "lowest score including improvements below min_delta",
                               "conditions": stopping},
            "objectives": {name: OBJECTIVES[name] for name in args.objectives},
            "log1p_targets": ["log_mse", "lds"], "tweedie_variance_power": 1.5,
            "weights": "train_weight, times LDS factor when enabled, no validation weights",
            "lds": {**LDS, "kernel": "Gaussian, truncate=3, zero padding",
                    "factor": "inverse sqrt, mean 1, cap, multiply by train_weight, normalize to mean 1"},
            "history_mode": args.history_mode, "history": args.history,
            "history_sha256": file_hash(args.history) if args.history else None,
            "history_group": ("has_listens" if args.history_mode in ("mask", "full") else
                              "has_history") if args.history else None,
        })
        print(metrics.loc[(metrics.source == "Medium") & (metrics.group == "all"),
                          ["condition", "mae", "rmse_log"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/normalized-v2.5"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sources", nargs="+", choices=("D0", "D1"), default=["D0", "D1"])
    parser.add_argument("--objectives", nargs="+", choices=list(OBJECTIVES), default=list(OBJECTIVES))
    parser.add_argument("--history", type=Path)
    parser.add_argument("--history-mode", choices=("none", "counts", "mask", "full"), default="none")
    args = parser.parse_args()
    if args.history_mode != "none" and args.history is None:
        parser.error("--history is required for the selected --history-mode")
    if any(len(items) != len(set(items)) for items in (args.sources, args.objectives)):
        parser.error("duplicate sources or objectives")
    run(args)


if __name__ == "__main__":
    main()
