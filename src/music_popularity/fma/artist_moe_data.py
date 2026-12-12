"""Shared split checks, train-only history transforms and unweighted validation reports."""
from pathlib import Path

import numpy as np
import pandas as pd

from .common import load_json


SPLIT_SIZES = {
    "training": {"Medium": 17285, "Large": 11385},
    "validation": {"Medium": 2111, "Large": 1381},
    "test": {"Medium": 2147},
}
ACTIVITY = ["prior_track_count", "prior_album_count", "career_length"]
LISTENS = ["prior_listens_mean", "prior_listens_median", "prior_listens_max",
           "recent_90d_listens", "unique_listeners_90d", "popularity_growth"]
BANDS = ("low", "mid", "high")


def is_medium(frame):
    return frame["source"].eq("Medium")


def load_frame(dataset, include_test=False):
    """Keep the published row order. Neither train nor validation needs the test labels."""
    root = Path(dataset)
    meta = load_json(root / "dataset.json")
    names = meta["model_inputs"]["numeric"]
    if meta["version"] != "normalized-v2.5" or len(names) != 148 or len(set(names)) != 148:
        raise ValueError("Expected normalized-v2.5 with 148 distinct acoustic features")
    splits = list(SPLIT_SIZES) if include_test else ["training", "validation"]
    frame = pd.read_parquet(root / "manifest.parquet", filters=[("split", "in", splits)]).reset_index(drop=True)
    if frame.track_id.isna().any() or frame.track_id.duplicated().any():
        raise ValueError("Missing or duplicate track_id")
    sizes = frame.groupby(["split", "source"], observed=True).size().to_dict()
    if sizes != {(s, key): n for s in splits for key, n in SPLIT_SIZES[s].items()}:
        raise ValueError(f"Unexpected source counts: {sizes}")
    for key in ("artist_id", "album_id"):
        known = frame[frame[key] > 0]
        if known.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f"{key} crosses splits")
    counts = frame.listens.to_numpy()
    cuts = [380, 442, 571, 838, 1378, 2458, 4695, 9272]
    if (not np.isfinite(counts).all() or (counts < 0).any() or (counts >= cuts[-1]).any()
            or not np.array_equal(1 + np.searchsorted(cuts, counts, side="right"), frame.stanine_grade)
            or not np.allclose(np.log1p(counts), frame.log_listens)):
        raise ValueError("Target or stanine mismatch")
    weights = frame.loc[frame.split == "training", "train_weight"]
    if (not np.isfinite(frame[names]).all().all() or not np.isfinite(weights).all()
            or (weights <= 0).any()):
        raise ValueError("Invalid training weights or nonfinite T148 features")
    return frame, names


def read_history(features_path, mode):
    if mode == "none":
        return None
    if not features_path or mode not in ("counts", "mask", "full"):
        raise ValueError("History mode requires an artist-features file")
    return pd.read_parquet(features_path).set_index("track_id", verify_integrity=True)


def _history_values(frame, table, mode):
    if mode == "none":
        return np.empty((len(frame), 0)), []
    if not frame.track_id.isin(table.index).all():
        raise ValueError("Expected one history row per requested track, including missing histories")
    rows = table.loc[frame.track_id]
    names = ["prior_track_count"] if mode == "counts" else ACTIVITY + LISTENS
    values = rows[names].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    valid_activity = rows.has_history.fillna(False).astype(bool).to_numpy()
    values[~valid_activity, :len(ACTIVITY)] = np.nan
    if mode != "counts":
        valid_listens = rows.has_listens.fillna(False).astype(bool).to_numpy()
        values[~valid_listens, len(ACTIVITY):] = np.nan
    for j, name in enumerate(names):
        if name != "popularity_growth":
            if (values[:, j] < 0).any():
                raise ValueError(f"Negative history value in {name}")
            values[:, j] = np.log1p(values[:, j])
    if np.isinf(values).any():
        raise ValueError("Invalid nonfinite history value")
    return values, names


def fit_history(train, table, mode):
    x, names = _history_values(train, table, mode)
    center, scale = [], []
    for column in x.T:
        known = column[np.isfinite(column)]
        center.append(float(known.mean()) if known.size else 0.)
        scale.append(float(known.std()) if known.size and known.std() > 1e-8 else 1.)
    return {"mode": mode, "names": names, "center": center, "scale": scale,
            "seen": np.isfinite(x).any(axis=0).tolist()}


def transform_history(frame, table, stats):
    x, names = _history_values(frame, table, stats["mode"])
    if names != stats["names"]:
        raise ValueError("Incompatible history schema")
    observed = np.isfinite(x) & np.asarray(stats["seen"], dtype=bool)
    x = np.where(observed, (x - stats["center"]) / stats["scale"], 0.)
    if stats["mode"] == "mask":
        x[:, len(ACTIVITY):] = 0.
    return x.astype(np.float32), observed.astype(np.float32)


def history_arrays(train, eval_frame, features_path, mode):
    table = read_history(features_path, mode)
    stats = fit_history(train, table, mode)
    return (*transform_history(train, table, stats), *transform_history(eval_frame, table, stats), stats["names"])


def prediction_frame(frame, prediction, condition, seed, gate_probs=None, experts=None,
                     history_available=None):
    out = frame[["track_id", "split", "source", "genre", "stanine_grade", "listens"]].reset_index(drop=True)
    out = out.assign(condition=condition, seed=seed, prediction=np.asarray(prediction, dtype=float))
    if not np.isfinite(out.prediction).all() or (out.prediction < 0).any():
        raise ValueError("Predicted counts must be finite and nonnegative")
    if history_available is not None:
        out["history_available"] = np.asarray(history_available, dtype=bool)
    for prefix, values in (("p", gate_probs), ("expert", experts)):
        if values is None:
            continue
        x = np.asarray(values, dtype=float)
        if x.shape != (len(out), 3) or not np.isfinite(x).all() or (x < 0).any():
            raise ValueError(f"Invalid {prefix} output")
        if prefix == "p" and not np.allclose(x.sum(axis=1), 1., atol=1e-5):
            raise ValueError("Invalid probability sum")
        for j, band in enumerate(BANDS):
            out[f"{prefix}_{band}"] = x[:, j]
    return out


def _metrics(part):
    y = part.listens.to_numpy(float)
    p = part.prediction.to_numpy(float)
    error = p - y
    squared_log = (np.log1p(p) - np.log1p(y)) ** 2
    genre_mse = pd.Series(squared_log).groupby(part.genre.to_numpy()).mean()
    k = int(np.ceil(len(y) * .1))
    ids = part.track_id.to_numpy()
    top = np.lexsort((ids, -y))[:k]
    predicted_top = np.lexsort((ids, -p))[:k]
    return dict(n=len(y), mae=np.abs(error).mean(), bias=error.mean(),
                rmse_log=np.sqrt(squared_log.mean()), macro_genre_rmse_log=np.sqrt(genre_mse).mean(),
                wape=np.abs(error).sum() / y.sum() if y.sum() else np.nan,
                top10_recall=np.intersect1d(top, predicted_top).size / k,
                mean_actual=y.mean(), mean_prediction=p.mean())


def evaluate_predictions(predictions):
    """All groups use the same held-out predictions. WAPE and recall are fractions."""
    result = []
    for keys, rows in predictions.groupby(["condition", "seed", "split"], sort=False, observed=True):
        if rows.track_id.duplicated().any():
            raise ValueError("Repeated prediction within a condition")
        for source in ("all", "Medium", "Large"):
            f = rows if source == "all" else rows.loc[rows.source == source]
            if f.empty:
                continue
            band = np.select([f.stanine_grade <= 3, f.stanine_grade <= 6], [0, 1], default=2)
            groups = {"all": np.ones(len(f), bool), **{b: band == i for i, b in enumerate(BANDS)}}
            if "history_available" in f and f.history_available.notna().all():
                available = f.history_available.to_numpy(bool)
                groups.update(observed=available, missing=~available)
            for group, active in groups.items():
                if not active.any():
                    continue
                part = f.loc[active]
                rec = dict(condition=keys[0], seed=keys[1], split=keys[2], source=source,
                           group=group, **_metrics(part))
                if "p_low" in part and part.p_low.notna().all():
                    probs = part[[f"p_{b}" for b in BANDS]].to_numpy()
                    guessed = probs.argmax(1)
                    for j, name in enumerate(BANDS):
                        rec[f"mean_p_{name}"] = probs[:, j].mean()
                        rec[f"predicted_{name}"] = int((guessed == j).sum())
                    high = band[active] == 2
                    rec["high_recall"] = (guessed[high] == 2).mean() if high.any() else np.nan
                result.append(rec)
    return pd.DataFrame(result)
