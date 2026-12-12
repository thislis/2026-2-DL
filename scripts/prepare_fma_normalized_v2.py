"""Prepare a filtered FMA table and a read-only mapping to the packed Mel frames."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.artifacts import new_directory
from music_popularity.fma.common import file_hash, load_json, write_json
from music_popularity.fma.imbalance_inputs import fit_normalization
from prepare_fma_normalized import (
    DEFAULT_SOURCE, balance_report, normalize_acoustics, quality_reasons, read_source,
)


DEFAULT_PACK = Path("runs/fma-stanine-resplit-v2/mel-cache")
DEFAULT_OUTPUT = Path("data/processed/fma-normalized-v2")


def filter_training(frame, preprocess):
    reasons = quality_reasons(frame, preprocess)
    near_silent = frame.rms.le(1e-5) & frame.silence_ratio.ge(0.75)
    reasons.loc[near_silent & reasons.eq("")] = "near_silent_clip"
    training = frame.split.eq("training")
    usable = frame.loc[training & reasons.eq("")]
    if usable.empty or usable.source.isna().any():
        raise ValueError("Expected usable training tracks with a known source")

    # The source collections differ substantially in their listening distributions.
    thresholds = {}
    for source, group in usable.groupby("source", observed=True):
        q1, q3 = group.log_listens.quantile([0.25, 0.75])
        outer = np.expm1(q3 + 3 * (q3 - q1))
        p999 = group.listens.quantile(0.999)
        upper = max(outer, p999)
        thresholds[source] = {
            "training_tracks": len(group), "p999": p999,
            "log_iqr_upper_in_listens": outer, "upper_listens": upper,
        }
        reasons.loc[group.index[group.listens.gt(upper)]] = "extreme_listens"

    excluded = training & reasons.ne("")
    audit = frame.loc[excluded, [
        "split", "source", "genre", "listens", "stanine_grade", "rms", "silence_ratio", "valid_samples",
    ]].copy()
    audit["reason"] = reasons.loc[excluded]
    audit["decoded_seconds"] = audit.valid_samples / preprocess["sample_rate"]
    bounds = {name: values["upper_listens"] for name, values in thresholds.items()}
    audit["upper_listens"] = audit.source.map(bounds).where(audit.reason.eq("extreme_listens"))
    kept = frame.loc[~excluded].copy()
    kept["audio_quality_flag"] = reasons.loc[kept.index]
    review = kept.clipping_ratio.ge(0.25) & kept.audio_quality_flag.eq("")
    kept.loc[review, "audio_quality_flag"] = "review_clipping"
    return kept, audit, thresholds


def genre_weights(training):
    """Temper genre imbalance while preserving each source's total loss weight."""
    sizes = training.groupby(["source", "genre"], observed=True).genre.transform("size")
    weights = 1 / np.sqrt(sizes)
    source = training.source
    relative = weights / weights.groupby(source).transform("mean")
    bounded = relative.clip(0.5, 2.0)
    return bounded / bounded.groupby(source).transform("mean")


def save_mel_stats(packed_dir, signature, acoustic, train_rows, destination):
    if load_json(packed_dir / "source.json") != signature:
        raise ValueError("Packed Mel rows belong to a different source dataset")
    mels = np.load(packed_dir / "mels.npy", mmap_mode="r", allow_pickle=False)
    masks = np.load(packed_dir / "masks.npy", mmap_mode="r", allow_pickle=False)
    if (mels.shape != (len(acoustic), 128, 1292) or masks.shape != (len(acoustic), 1292)
            or masks.dtype != np.bool_):
        raise ValueError("Unexpected packed Mel bank or masks")
    print(f"Fitting Mel statistics on {len(train_rows):,} training tracks", flush=True)
    stats = fit_normalization(acoustic.to_numpy(dtype=np.float64), mels, masks, train_rows)
    np.savez(destination, mel_mean=stats["mel_mean"], mel_std=stats["mel_std"])


def build(source, packed_dir, output):
    if any(output.resolve().is_relative_to(path.resolve()) for path in (source, packed_dir)):
        raise ValueError("Use a new output directory outside the source and Mel cache")
    with new_directory(output) as staging:
        files = ["manifest.parquet", "acoustic.parquet", "preprocess.json", "feature_schema.json",
                 "reference-label-spec.json", "features-complete.json"]
        hashes = {name: file_hash(source / name) for name in files}
        mel_source = {"manifest": hashes["manifest.parquet"], "features": hashes["features-complete.json"]}
        marker = load_json(source / "features-complete.json")
        for name in ("acoustic.parquet", "feature_schema.json"):
            if marker["files"][name] != hashes[name]:
                raise ValueError(f"Source feature resource changed: {name}")

        frame, acoustic = read_source(source)
        frame["mel_row"] = np.arange(len(frame))
        preprocess = load_json(source / "preprocess.json")
        kept, audit, thresholds = filter_training(frame, preprocess)
        train = kept.split.eq("training")
        training = kept.loc[train]
        normalized, stats = normalize_acoustics(acoustic.loc[kept.index], train.to_numpy())
        kept["train_weight"] = genre_weights(training)
        report = balance_report(frame.loc[frame.split.eq("training")], kept.loc[train])
        genres = sorted(training.genre.unique())
        vocab = {genre: i for i, genre in enumerate(genres, start=1)}
        write_json(staging / "genre_vocab.json", {"UNK": 0, **vocab})
        report.to_csv(staging / "balance.csv", index=False)
        audit.to_csv(staging / "exclusions.csv")
        stats.to_csv(staging / "feature-stats.csv", index=False)
        table = kept.join(normalized, validate="one_to_one").reset_index()
        table.to_parquet(staging / "manifest.parquet", index=False)
        save_mel_stats(packed_dir, mel_source, acoustic, training.mel_row, staging / "mel-stats.npz")
        write_json(staging / "dataset.json", {
            "version": "fma-normalized-v2", "source_dataset": source.name, "source_sha256": hashes,
            "source_rows": frame.split.value_counts().to_dict(), "output_rows": kept.split.value_counts().to_dict(),
            "exclusions": audit.reason.value_counts().to_dict(), "training_upper_bounds": thresholds,
            "audio_rule": {"sample_rate": preprocess["sample_rate"], "min_seconds": preprocess["min_duration_sec"],
                           "near_silent_rms_max": 1e-5, "near_silent_fraction_min": 0.75,
                           "review_clipping_ratio_min": 0.25},
            "model_inputs": {"numeric": list(normalized.columns), "categorical": ["genre"]},
            "targets": {"regression": "log_listens", "ordinal": "stanine_grade"},
            "stanine_reference": load_json(source / "reference-label-spec.json"),
            "numeric_transform": "Training median imputation, clip, subtract median, divide by scale "
                                 "using feature-stats.csv. Already applied to manifest.parquet.",
            "weights": "Inverse square root of genre frequency within source, normalized to source mean "
                       "one, clipped to [0.5, 2], renormalized to source mean one. Training only.",
            "mel_source": mel_source, "mel_row": "Zero-based row of the original packed Mel bank",
        })
    print(f"{output}: {len(table):,} tracks, {len(training):,} training")
    print(audit.reason.value_counts().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--packed-dir", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    build(args.source, args.packed_dir, args.output)
