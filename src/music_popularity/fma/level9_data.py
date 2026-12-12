"""Build the six training cohorts for the FMA grade-9 and mean/median study."""

import hashlib

import numpy as np
import pandas as pd

from .common import object_hash
from .imbalance_data import SPLITS, TRACK_COLUMNS


# Each pair compares the same treatment with and without Experimental tracks.
CONDITIONS = {
    1: ("baseline", True),
    2: ("baseline", False),
    3: ("exclude-grade9", True),
    4: ("exclude-grade9", False),
    5: ("match-mean-median", True),
    6: ("match-mean-median", False),
}


def _priority(track_id):
    key = f"42:{int(track_id)}".encode("ascii")
    return int.from_bytes(hashlib.sha256(key).digest(), "big")


def _match_mean_median(pool):
    """Return the first eligible pool in the plan's paired-removal order."""
    median = pool.listens.median()
    if median == 0:
        return pool.iloc[:0], "Relative mean/median gap is undefined at a zero median."

    ordered = pool.sort_values(["listens", "track_id"])
    n = len(ordered)
    # Keep both middle tracks for even n and the single middle track for odd n.
    lower = ordered.iloc[:(n - 1) // 2]
    upper = ordered.iloc[n // 2 + 1:]
    lower = lower.assign(priority=lower.track_id.map(_priority)).sort_values(["priority", "track_id"])
    upper = upper.loc[upper.track_id.map(lambda track_id: _priority(track_id) % 100 != 0)]
    upper = upper.sort_values(["listens", "track_id"], ascending=[False, True])

    pairs = len(upper)  # The two sides began with equal size; only upper tracks are protected.
    pair_sums = lower.listens.to_numpy(dtype=float)[:pairs] + upper.listens.to_numpy(dtype=float)
    sums = pool.listens.sum() - np.r_[0.0, np.cumsum(pair_sums)]
    remaining = n - 2 * np.arange(pairs + 1)
    target_sums = remaining * median
    # Compare totals to avoid rounding the mean or a displayed percentage at 5%.
    eligible = np.flatnonzero(100 * np.abs(sums - target_sums) <= 5 * target_sums)
    if not len(eligible):
        gap = np.min(np.abs(sums - target_sums) / target_sums)
        return pool.iloc[:0], f"No paired removal reached a 5% relative gap (minimum {gap:.8%})."

    k = int(eligible[0])
    removed = pd.concat([lower.track_id.iloc[:k], upper.track_id.iloc[:k]])
    return pool.loc[~pool.track_id.isin(removed)], None


def _summarize(frame):
    counts = frame.listens
    mean = float(counts.mean()) if len(counts) else None
    median = float(counts.median()) if len(counts) else None
    quantiles = counts.quantile([0.90, 0.95, 0.99])
    by_grade = frame.stanine_grade.value_counts()
    by_genre_grade = frame.groupby(["genre", "stanine_grade"], observed=True).size()
    genre_grade_counts = {}
    for (genre, grade), n in by_genre_grade.items():
        genre_grade_counts.setdefault(str(genre), {})[str(int(grade))] = int(n)
    return {
        "tracks": len(frame),
        "experimental_tracks": int(frame.genre.eq("Experimental").sum()),
        "grade9_tracks": int(by_grade.get(9, 0)),
        "mean_listens": mean,
        "median_listens": median,
        "relative_gap": abs(mean - median) / median if median else None,
        "p90_listens": float(quantiles.loc[0.90]) if len(counts) else None,
        "p95_listens": float(quantiles.loc[0.95]) if len(counts) else None,
        "p99_listens": float(quantiles.loc[0.99]) if len(counts) else None,
        "max_listens": float(counts.max()) if len(counts) else None,
        "grade_counts": {str(grade): int(by_grade.get(grade, 0)) for grade in range(1, 10)},
        "genre_counts": {name: sum(grades.values()) for name, grades in genre_grade_counts.items()},
        "genre_grade_counts": genre_grade_counts,
    }


def prepare_cohorts(manifest):
    """Return condition records with training IDs in manifest order and JSON-ready summaries."""
    missing = set(TRACK_COLUMNS).difference(manifest.columns)
    if missing:
        raise ValueError(f"Missing cohort manifest columns: {sorted(missing)}")
    ids = manifest.track_id
    if not pd.api.types.is_integer_dtype(ids) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Cohort manifest must have unique, nonmissing integer track IDs")
    if set(manifest.split.unique()) != set(SPLITS) or manifest.genre.isna().any():
        raise ValueError("Cohort manifest requires all three splits and a genre for every track")
    training = manifest.loc[manifest.split.eq("training"), TRACK_COLUMNS]
    listens = training.listens.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(listens).all() or (listens < 0).any():
        raise ValueError("Training listens must be finite and nonnegative")
    if not training.stanine_grade.isin(range(1, 10)).all():
        raise ValueError("Training grades must be in the range 1 to 9")

    cohorts = {}
    for condition, (mode, include_experimental) in CONDITIONS.items():
        pool = training if include_experimental else training.loc[training.genre.ne("Experimental")]
        reason = None
        if mode == "exclude-grade9":
            pool = pool.loc[pool.stanine_grade.lt(9)]
        if pool.empty:
            reason = "No training tracks remain after filtering."
        elif mode == "match-mean-median":
            pool, reason = _match_mean_median(pool)
        train_ids = pool.track_id.tolist()
        cohorts[condition] = {
            "mode": mode, "include_experimental": include_experimental,
            "status": "ready" if reason is None else "unavailable", "reason": reason,
            "train_ids": train_ids, "train_ids_sha256": object_hash(train_ids),
            "summary": _summarize(pool),
        }
    return cohorts
