"""Build a new track-level FMA tabular dataset from the extracted T148 features."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.artifacts import new_directory
from music_popularity.fma.common import file_hash, load_json, write_json


DEFAULT_SOURCE = Path("data/processed/fma-medium-large-resplit-v2")
DEFAULT_OUTPUT = Path("data/processed/fma-normalized-v1")


def read_source(source):
    manifest = pd.read_parquet(source / "manifest.parquet").set_index("track_id", verify_integrity=True)
    acoustic = pd.read_parquet(source / "acoustic.parquet")
    if "track_id" in acoustic:
        acoustic = acoustic.set_index("track_id", verify_integrity=True)
    names = load_json(source / "feature_schema.json")["names"]
    if len(names) != 148 or len(set(names)) != 148 or set(acoustic.columns) != set(names):
        raise ValueError("Expected the 148 named T148 columns from feature_schema.json")
    if (manifest.index.hasnans or not acoustic.index.is_unique
            or not manifest.index.sort_values().equals(acoustic.index.sort_values())):
        raise ValueError("Manifest and acoustic track IDs must match one to one")
    if (set(manifest.split.unique()) != {"training", "validation", "test"}
            or manifest.genre.isna().any()):
        raise ValueError("Expected the source splits and a genre for each track")
    counts = manifest.listens.to_numpy()
    cutoffs = load_json(source / "reference-label-spec.json")["cutoffs"]
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or not np.array_equal(manifest.stanine_grade, 1 + np.searchsorted(cutoffs, counts, side="right"))
            or not np.allclose(manifest.log_listens, np.log1p(counts), rtol=1e-6, atol=1e-7)):
        raise ValueError("Source listens, log_listens and fixed stanine labels must agree")
    return manifest, acoustic.loc[manifest.index, names]


def quality_reasons(frame, preprocess):
    sample_rate = preprocess["sample_rate"]
    min_samples = int(np.ceil(preprocess["min_duration_sec"] * sample_rate))
    reasons = pd.Series("", index=frame.index)
    reasons.loc[frame.valid_samples.lt(min_samples)] = "short_decoded_clip"
    reasons.loc[frame.rms.eq(0)] = "silent_clip"
    invalid = (~np.isfinite(frame.valid_samples) | ~np.isfinite(frame.rms)
               | frame.rms.lt(0) | frame.valid_samples.le(0))
    reasons.loc[invalid] = "invalid_audio_measurement"
    return reasons


def normalize_acoustics(acoustic, training):
    raw = acoustic.to_numpy(dtype=np.float64, copy=True)
    raw[~np.isfinite(raw)] = np.nan
    fit = raw[training]
    if np.isnan(fit).all(axis=0).any():
        raise ValueError("Each feature needs a finite value in the retained training split")
    p005, q1, median, q3, p995 = np.nanquantile(fit, [0.005, 0.25, 0.5, 0.75, 0.995], axis=0)
    iqr = q3 - q1
    lower = np.minimum(p005, q1 - 3 * iqr)
    upper = np.maximum(p995, q3 + 3 * iqr)
    scale = np.where(iqr > 0, iqr, np.nanstd(fit, axis=0))
    scale = np.where(scale > 0, scale, 1.0)
    stats = pd.DataFrame({
        "feature": acoustic.columns, "lower": lower, "upper": upper, "median": median, "scale": scale,
        "training_clipped_low": np.sum(fit < lower, axis=0),
        "training_clipped_high": np.sum(fit > upper, axis=0),
        "training_imputed": np.sum(np.isnan(fit), axis=0),
    })
    imputed = np.where(np.isfinite(raw), raw, median)
    normalized = ((np.clip(imputed, lower, upper) - median) / scale).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized inputs must be finite")
    return pd.DataFrame(normalized, index=acoustic.index, columns=acoustic.columns), stats


def balance_training(training):
    # Temper both marginal frequencies so a rare genre/grade pair cannot dominate.
    weights = pd.Series(1.0, index=training.index)
    for field in ("genre", "stanine_grade"):
        counts = training[field].value_counts()
        weights *= (len(training) / (len(counts) * training[field].map(counts))) ** 0.25
    bounded = (weights / weights.mean()).clip(0.5, 2.0)
    return bounded / bounded.mean()


def balance_report(original, retained):
    tables = []
    for field in ("genre", "stanine_grade"):
        counts = original[field].value_counts().sort_index().rename("original_tracks")
        grouped = retained.groupby(field, observed=True).train_weight
        table = pd.concat([counts, grouped.size().rename("retained_tracks"),
                           grouped.sum().rename("weighted_tracks")], axis=1).fillna(0)
        table["original_share"] = table.original_tracks / len(original)
        table["weighted_share"] = table.weighted_tracks / retained.train_weight.sum()
        tables.append(table.rename_axis("value").reset_index().assign(field=field))
    return pd.concat(tables, ignore_index=True)


def build(source, output):
    source, output = Path(source), Path(output)
    if output.resolve().is_relative_to(source.resolve()):
        raise ValueError("Select a destination outside the source dataset")
    with new_directory(output) as staging:
        manifest, acoustic = read_source(source)
        preprocess = load_json(source / "preprocess.json")
        reasons = quality_reasons(manifest, preprocess)
        source_train = manifest.split.eq("training")
        excluded = source_train & reasons.ne("")
        audit = manifest.loc[excluded, ["split", "genre", "listens", "stanine_grade", "valid_samples", "rms"]].copy()
        audit["decoded_seconds"] = audit.valid_samples / preprocess["sample_rate"]
        audit["reason"] = reasons[excluded]
        audit.to_csv(staging / "exclusions.csv")

        tracks = manifest.loc[~excluded].copy()
        tracks["audio_quality_flag"] = reasons.loc[tracks.index]
        training = tracks.split.eq("training")
        if not training.any():
            raise ValueError("No usable training tracks")
        normalized, stats = normalize_acoustics(acoustic.loc[tracks.index], training.to_numpy())
        tracks["train_weight"] = balance_training(tracks.loc[training])
        stats.to_csv(staging / "feature-stats.csv", index=False)
        balance_report(manifest.loc[source_train], tracks.loc[training]).to_csv(staging / "balance.csv", index=False)
        table = tracks.join(normalized, validate="one_to_one").reset_index()
        table.to_parquet(staging / "manifest.parquet", index=False)

        files = ["manifest.parquet", "acoustic.parquet", "feature_schema.json", "preprocess.json",
                 "reference-label-spec.json"]
        write_json(staging / "dataset.json", {
            "version": "fma-normalized-v1", "source_dataset": source.name,
            "source_sha256": {name: file_hash(source / name) for name in files},
            "model_inputs": {"numeric": list(normalized.columns), "categorical": ["genre"]},
            "targets": {"regression": "log_listens", "ordinal": "stanine_grade", "original_count": "listens"},
            "stanine_reference": load_json(source / "reference-label-spec.json"),
            "audio_rule": {"sample_rate": preprocess["sample_rate"], "min_seconds": preprocess["min_duration_sec"],
                           "exclude_zero_rms": True, "filter_split": "training"},
            "numeric_transform": "Use feature-stats.csv in feature order: impute nonfinite with median, "
                                 "clip to [lower, upper], subtract median, divide by scale.",
            "weights": "Training only, inverse fourth root of genre and grade marginal frequencies, "
                       "mean-normalized, clipped to [0.5, 2], then normalized to mean one.",
            "source_rows": manifest.split.value_counts().to_dict(),
            "output_rows": tracks.split.value_counts().to_dict(),
            "exclusions": audit.reason.value_counts().to_dict(),
        })
    print(f"{output}: {len(table):,} tracks, {int(training.sum()):,} training, {len(audit):,} excluded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.source, args.output)
