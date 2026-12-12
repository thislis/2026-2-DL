"""Build normalized-v2.5 from the grade 1–8 tracks in all three v2 splits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.artifacts import new_directory
from music_popularity.fma.common import file_hash, load_json, write_json
from prepare_fma_normalized import DEFAULT_SOURCE, balance_report, normalize_acoustics, read_source
from prepare_fma_normalized_v2 import DEFAULT_OUTPUT as V2_DIR
from prepare_fma_normalized_v2 import DEFAULT_PACK, genre_weights, save_mel_stats


VERSION = "normalized-v2.5"
SPLITS = ("training", "validation", "test")


def load_inputs(parent, source):
    spec = load_json(parent / "dataset.json")
    if spec["version"] != "fma-normalized-v2":
        raise ValueError("Expected the fma-normalized-v2 parent dataset")
    for name in ("manifest.parquet", "acoustic.parquet", "feature_schema.json", "reference-label-spec.json"):
        if file_hash(source / name) != spec["source_sha256"][name]:
            raise ValueError(f"Raw input differs from the one used by v2: {name}")

    raw, acoustic = read_source(source)
    names = spec["model_inputs"]["numeric"]
    if names != list(acoustic.columns) or spec["stanine_reference"] != load_json(source / "reference-label-spec.json"):
        raise ValueError("The v2 feature order or fixed label reference differs from the source")
    # Refit from raw values. The parent table already clipped and scaled its T148 columns.
    columns = [*raw.columns, "mel_row", "audio_quality_flag"]
    frame = pd.read_parquet(parent / "manifest.parquet", columns=["track_id", *columns])
    frame = frame.set_index("track_id", verify_integrity=True)
    rows = raw.index.get_indexer(frame.index)
    if (rows < 0).any() or not np.array_equal(rows, frame.mel_row):
        raise ValueError("Parent tracks do not map to the same rows of the original Mel bank")
    if not raw.iloc[rows].equals(frame[raw.columns]):
        raise ValueError("Parent tracks disagree with the source metadata or grades")
    return spec, frame, acoustic


def build(parent, source, packed_dir, output):
    if any(output.resolve().is_relative_to(path.resolve()) for path in (parent, source, packed_dir)):
        raise ValueError("Choose a new directory outside the input datasets and Mel cache")
    with new_directory(output) as staging:
        spec, frame, acoustic = load_inputs(parent, source)
        excluded = frame.stanine_grade.eq(9)
        kept = frame.loc[~excluded].copy()
        if (set(kept.split) != set(SPLITS) or not kept.stanine_grade.between(1, 8).all()
                or kept.listens.ge(spec["stanine_reference"]["cutoffs"][-1]).any()):
            raise ValueError("Expected all three splits with only the original grades 1–8")
        train = kept.split.eq("training")
        training = kept.loc[train]
        features, stats = normalize_acoustics(acoustic.loc[kept.index], train.to_numpy())
        kept["train_weight"] = genre_weights(training)
        genres = sorted(training.genre.unique())
        vocab = {genre: number for number, genre in enumerate(genres, start=1)}
        write_json(staging / "genre_vocab.json", {"UNK": 0, **vocab})
        stats.to_csv(staging / "feature-stats.csv", index=False)
        balance_report(training, kept.loc[train]).to_csv(staging / "balance.csv", index=False)
        table = kept.join(features, validate="one_to_one").reset_index()
        table.to_parquet(staging / "manifest.parquet", index=False)
        save_mel_stats(packed_dir, spec["mel_source"], acoustic, training.mel_row, staging / "mel-stats.npz")

        inherited = ("model_inputs", "targets", "stanine_reference", "numeric_transform",
                     "weights", "mel_source", "mel_row")
        metadata = {key: spec[key] for key in inherited}
        metadata.update({
            "version": VERSION, "source_dataset": spec["version"],
            "source_sha256": {name: file_hash(parent / name) for name in ("dataset.json", "manifest.parquet")},
            "raw_dataset": spec["source_dataset"], "raw_sha256": spec["source_sha256"],
            "source_rows": frame.split.value_counts().to_dict(),
            "output_rows": kept.split.value_counts().to_dict(),
            "allowed_grades": list(range(1, 9)),
            "excluded_grade": 9,
            "excluded_by_split": frame.loc[excluded, "split"].value_counts().reindex(SPLITS, fill_value=0).to_dict(),
        })
        write_json(staging / "dataset.json", metadata)
    print(f"{output}: {len(kept):,} tracks")
    print(metadata["output_rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=V2_DIR)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--packed-dir", type=Path, default=DEFAULT_PACK)
    parser.add_argument("--output", type=Path, default=Path("data/processed") / VERSION)
    args = parser.parse_args()
    build(args.parent, args.source, args.packed_dir, args.output)
