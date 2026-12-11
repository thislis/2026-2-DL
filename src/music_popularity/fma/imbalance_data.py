"""Prepare the fixed track cohorts for the FMA genre imbalance experiment."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import write_json


SPLITS = ("training", "validation", "test")
COHORT_NAMES = {
    (False, False): "baseline",
    (True, False): "outlier",
    (False, True): "cap",
    (True, True): "outlier-cap",
}
IQR_MULTIPLIER = 1.5
CAP_DIVISOR = 10
TRACK_COLUMNS = ["track_id", "split", "genre", "listens", "stanine_grade"]


def genre_iqr_outliers(frame, values):
    """Flag finite values within each genre, preserving the input row order."""
    reasons = np.full(len(frame), "", dtype=object)
    thresholds = []
    for genre, positions in frame.groupby("genre", observed=True).indices.items():
        positions = positions[np.isfinite(values[positions])]
        group = values[positions]
        n_tracks = len(group)
        if not n_tracks:
            continue
        q1, q3 = np.quantile(group, (0.25, 0.75), method="linear")
        iqr = q3 - q1
        lower = upper = None
        if n_tracks < 4:
            status = "fewer_than_four_training_tracks"
        elif iqr == 0:
            status = "zero_iqr"
        else:
            status = "applied"
            lower = q1 - IQR_MULTIPLIER * iqr
            upper = q3 + IQR_MULTIPLIER * iqr
            reasons[positions[group < lower]] = "outlier_lower"
            reasons[positions[group > upper]] = "outlier_upper"
        thresholds.append({
            "genre": genre, "tracks": n_tracks, "q1": q1, "q3": q3,
            "iqr": iqr, "lower": lower, "upper": upper, "status": status,
        })
    return reasons, pd.DataFrame(thresholds)


def _outlier_reasons(training):
    reasons, thresholds = genre_iqr_outliers(training, np.log1p(training.listens.to_numpy(dtype=np.float64)))
    return reasons, thresholds.rename(columns={
        "tracks": "training_tracks", "q1": "q1_log1p", "q3": "q3_log1p",
        "iqr": "iqr_log1p", "lower": "lower_log1p", "upper": "upper_log1p",
    })


def _cap_order(training, seed):
    track_ids = training.track_id.to_numpy()
    ordered = []
    for genre, positions in training.groupby("genre", observed=True).indices.items():
        priorities = []
        for position in positions:
            track_id = int(track_ids[position])
            key = json.dumps([seed, "training", genre, track_id], ensure_ascii=False, separators=(",", ":"))
            priorities.append((hashlib.sha256(key.encode("utf-8")).digest(), track_id, position))
        ordered.append(np.asarray([item[2] for item in sorted(priorities)], dtype=np.intp))
    return ordered


def _capped_reasons(reasons, ordered, cap):
    reasons = reasons.copy()
    for positions in ordered:
        eligible = positions[reasons[positions] == ""]
        reasons[eligible[cap:]] = "genre_cap"
    return reasons


def _audit_cohort(frame, reasons, name):
    retained = reasons == ""
    outliers = np.isin(reasons, ("outlier_lower", "outlier_upper"))
    return frame.assign(
        cohort=name, retained=retained, reason=reasons,
        retained_artist_id=frame.artist_id.where(retained),
        excluded_outlier_lower=reasons == "outlier_lower", excluded_outlier_upper=reasons == "outlier_upper",
        excluded_genre_cap=reasons == "genre_cap",
        excluded_grade_8=~retained & (frame.stanine_grade == 8),
        excluded_grade_9=~retained & (frame.stanine_grade == 9),
        excluded_outlier_grade_8=outliers & (frame.stanine_grade == 8),
        excluded_outlier_grade_9=outliers & (frame.stanine_grade == 9),
    )


def _write_counts(output, audit, caps):
    counts = {
        "original_tracks": ("track_id", "size"),
        "retained_tracks": ("retained", "sum"),
    }
    counts.update({column: (column, "sum") for column in audit if column.startswith("excluded_")})
    artists = {
        "original_artists": ("artist_id", "nunique"),
        "retained_artists": ("retained_artist_id", "nunique"),
    }
    for filename, keys, extra in (
        ("split-counts.csv", ["cohort", "split"], artists),
        ("genre-counts.csv", ["cohort", "split", "genre"], artists),
        ("cohort-counts.csv", ["cohort", "split", "genre", "stanine_grade"], {}),
    ):
        result = audit.groupby(keys, sort=False, observed=True).agg(**counts, **extra).reset_index()
        cap_applied = result.cohort.isin([COHORT_NAMES[False, True], COHORT_NAMES[True, True]])
        result["genre_cap"] = result.split.map(caps).where(cap_applied).astype("Int64")
        result["retained_fraction"] = result.retained_tracks / result.original_tracks
        result["excluded_outlier_fraction"] = (
            result.excluded_outlier_lower + result.excluded_outlier_upper
        ) / result.original_tracks
        result.to_csv(output / filename, index=False)


def prepare_cohorts(frame, output, seed=42):
    """Filter training only and return cohort positions in the original manifest order."""
    missing = set(TRACK_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing cohort manifest columns: {sorted(missing)}")
    if (not pd.api.types.is_integer_dtype(frame.track_id) or frame.track_id.isna().any()
            or frame.track_id.duplicated().any()):
        raise ValueError("Cohort manifest must have unique, nonmissing integer track IDs")
    if set(frame.split.unique()) != set(SPLITS) or frame.genre.isna().any():
        raise ValueError("Cohort manifest requires all three splits and a genre for every track")
    if not frame.stanine_grade.isin(range(1, 10)).all():
        raise ValueError("Cohort manifest requires stanine grades from 1 to 9")
    listens = frame.listens.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(listens).all() or (listens < 0).any():
        raise ValueError("Cohort manifest requires finite, nonnegative listens")

    frame = frame.reset_index(drop=True)
    artists = pd.to_numeric(frame["artist_id"], errors="coerce") if "artist_id" in frame else np.nan
    frame = frame[TRACK_COLUMNS].assign(artist_id=artists)
    frame["artist_id"] = frame.artist_id.where(frame.artist_id > 0)
    positions = {split: np.flatnonzero(frame.split.to_numpy() == split) for split in SPLITS}
    train_positions = positions["training"]
    training = frame.iloc[train_positions]
    cap = len(training) // CAP_DIVISOR
    caps = {"training": cap, "validation": None, "test": None}
    ordered = _cap_order(training, seed)
    baseline = np.full(len(training), "", dtype=object)
    outliers, thresholds = _outlier_reasons(training)
    reasons = {
        (False, False): baseline,
        (True, False): outliers,
        (False, True): _capped_reasons(baseline, ordered, cap),
        (True, True): _capped_reasons(outliers, ordered, cap),
    }
    common = {split: positions[split] for split in ("validation", "test")}
    cohorts = {
        key: {"training": train_positions[excluded == ""], **common}
        for key, excluded in reasons.items()
    }

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    track_ids = frame.track_id.to_numpy()
    write_json(output / "cohorts.json", {
        "selection_seed": seed,
        "split_caps": caps,
        "conditions": {
            COHORT_NAMES[key]: {split: track_ids[rows] for split, rows in splits.items()}
            for key, splits in cohorts.items()
        },
        "common": {split: track_ids[rows] for split, rows in common.items()},
    })
    thresholds.to_csv(output / "outlier-thresholds.csv", index=False)
    audits = []
    for key, excluded in reasons.items():
        all_reasons = np.full(len(frame), "", dtype=object)
        all_reasons[train_positions] = excluded
        audits.append(_audit_cohort(frame, all_reasons, COHORT_NAMES[key]))
    evaluation = frame.loc[frame.split != "training"]
    audits.append(_audit_cohort(evaluation, np.full(len(evaluation), "", dtype=object), "common"))
    audit = pd.concat(audits, ignore_index=True)
    audit.loc[~audit.retained, ["cohort", *TRACK_COLUMNS, "reason"]].to_csv(
        output / "track-exclusions.csv", index=False,
    )
    _write_counts(output, audit, caps)
    return cohorts, common
