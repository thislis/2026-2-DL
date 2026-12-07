"""Verify persisted pilot features and target-free online preprocessing.

No model is trained or evaluated. Test rows are checked only for cache integrity.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd

from music_popularity.fma.common import file_hash, load_json, write_json
from music_popularity.fma.preprocessing import prepare_clip
from music_popularity.fma.preprocessing.mel import frame_mask
from music_popularity.fma.preprocessing.schema import feature_schema, settings
from music_popularity.fma.training import ProcessedDataset


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compare(actual, expected, label, tolerance=1e-6):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, f"{label}: shape mismatch")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), f"{label}: nonfinite values")
    error = float(np.max(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    require(error <= tolerance, f"{label}: max absolute error {error} exceeds {tolerance}")
    return error


def verify(directory, expected_rows=1000):
    started = time.perf_counter()
    directory = Path(directory).resolve()
    marker = load_json(directory / "features-complete.json")
    manifest = pd.read_parquet(directory / "manifest.parquet")
    require(len(manifest) == expected_rows, f"Expected {expected_rows} rows, got {len(manifest)}")
    require(marker["rows"] == len(manifest), "Completion marker row count mismatch")
    required = {"acoustic.parquet", "stats.npz", "feature_schema.json", "preprocess.json", "genre_vocab.json"}
    required.update(f"mel-cache/{tid}.npz" for tid in manifest.track_id)
    require(required.issubset(marker["files"]), "Completion marker omits required resources")
    for name, digest in marker["files"].items():
        path = (directory / name).resolve()
        require(path.is_relative_to(directory), f"Resource escapes dataset directory: {name}")
        require(file_hash(path) == digest, f"Resource checksum mismatch: {name}")
    print(f"Verified {len(marker['files'])} artifact checksums", flush=True)

    data = ProcessedDataset(directory)
    preprocess = settings(data.preprocess)
    canonical_schema = feature_schema(preprocess)
    require(data.schema == canonical_schema, "Feature schema differs from canonical T148 schema")
    require(data.preprocess["feature_hash"] == canonical_schema["hash"], "Preprocess schema hash mismatch")
    require(data.numeric.shape == (expected_rows, 148), "Invalid numeric shape")
    require(np.isfinite(data.numeric).all(), "Nonfinite normalized numeric values")
    require(data.vocab.get("UNK") == 0, "UNK vocabulary must map to zero")
    split_counts = data.manifest.split.value_counts().to_dict()
    require(set(split_counts) == {"training", "validation", "test"}, "Pilot must contain all official splits")

    acoustic = pd.read_parquet(directory / "acoustic.parquet")
    if "track_id" in acoustic.columns:
        acoustic = acoustic.set_index("track_id")
    # Match extract.py's np.stack(raw) dtype for its train reductions. Promoting
    # float32 values to float64 before mean/std changes rounding and can create
    # false failures at the strict absolute tolerance for large spectral values.
    raw = acoustic.loc[data.manifest.track_id, data.names].to_numpy()
    require(np.issubdtype(raw.dtype, np.floating), "Raw T148 must use a floating dtype")
    require(np.isfinite(raw).all(), "Nonfinite raw T148 values")
    train_indices = data.indices("training")
    train = raw[train_indices]
    numeric_errors = {
        "numeric_median": compare(data.stats["numeric_median"], np.median(train, axis=0), "numeric median"),
        "numeric_mean": compare(data.stats["numeric_mean"], train.mean(axis=0), "numeric mean"),
        "numeric_std": compare(data.stats["numeric_std"], np.maximum(train.std(axis=0), 1e-6), "numeric std"),
    }
    expected_vocab = {"UNK": 0}
    genres = sorted(set(data.manifest.iloc[train_indices].genre) - {"unknown", "UNK"})
    expected_vocab.update({genre: index + 1 for index, genre in enumerate(genres)})
    require(data.vocab == expected_vocab, "Vocabulary differs from train-only vocabulary")

    mel_sum, mel_sq, mel_count = np.zeros(128), np.zeros(128), 0
    for index, row in enumerate(data.manifest.itertuples(index=False)):
        with np.load(directory / "mel-cache" / f"{row.track_id}.npz", allow_pickle=False) as cached:
            mel, mask = cached["mel"], cached["valid_frame_mask"]
            require(mel.shape == (128, 1292) and mel.dtype == np.float16, f"Invalid cached Mel for {row.track_id}")
            require(np.isfinite(mel).all(), f"Nonfinite Mel for {row.track_id}")
            require(mask.shape == (1292,) and mask.dtype == bool and mask.any(), f"Invalid mask for {row.track_id}")
            require(np.array_equal(mask, frame_mask(row.valid_samples)), f"Mask differs from valid samples for {row.track_id}")
            if row.split == "training":
                active = mel[:, mask].astype(np.float64)
                mel_sum += active.sum(axis=1)
                mel_sq += (active ** 2).sum(axis=1)
                mel_count += active.shape[1]
        normalized, normalized_mask = data.mel(index)
        require(normalized.shape == (1, 128, 1292) and np.isfinite(normalized).all(), f"Invalid normalized Mel for {row.track_id}")
        require(np.array_equal(mask, normalized_mask), f"Loaded mask differs for {row.track_id}")
        if (index + 1) % 250 == 0 or index + 1 == len(data.manifest):
            print(f"Verified Mel/mask {index + 1}/{len(data.manifest)}", flush=True)
    require(mel_count > 0, "No valid training Mel frames")
    mel_mean = mel_sum / mel_count
    mel_std = np.maximum(np.sqrt(np.maximum(mel_sq / mel_count - mel_mean ** 2, 0)), 1e-6)
    mel_errors = {
        "mel_mean": compare(data.stats["mel_mean"], mel_mean.astype(np.float32), "Mel mean"),
        "mel_std": compare(data.stats["mel_std"], mel_std.astype(np.float32), "Mel std"),
    }

    online_checks = []
    for split in ("training", "validation"):
        index = int(data.indices(split)[0])
        row = data.manifest.iloc[index]
        clip = prepare_clip(row.audio_path, segment_start=0, genre=row.genre,
                            preprocess=preprocess, stats=data.stats, genre_vocab=data.vocab)
        cached_mel, cached_mask = data.mel(index)
        require(clip.source_hash == row.source_hash, f"Online source hash differs for {row.track_id}")
        require(clip.clip_hash == row.audio_hash, f"Online PCM hash differs for {row.track_id}")
        require(clip.valid_samples == row.valid_samples, f"Online valid sample count differs for {row.track_id}")
        require(np.array_equal(clip.valid_frame_mask, cached_mask), f"Online mask differs for {row.track_id}")
        require(clip.genre_id == int(data.genres[index]), f"Online genre differs for {row.track_id}")
        online_checks.append({
            "track_id": int(row.track_id), "split": split, "segment_start_sec": clip.segment_start_sec,
            "source_sha256": clip.source_hash, "pcm_sha256": clip.clip_hash,
            "source_hash_equal": True, "pcm_hash_equal": True, "mask_equal": True,
            "mel_max_abs_error": compare(clip.mel, cached_mel, "online normalized Mel"),
            "numeric_max_abs_error": compare(clip.x_num, data.numeric[index], "online normalized T148"),
            "raw_numeric_max_abs_error": compare(clip.x_raw, raw[index], "online raw T148"),
        })
        print(f"Verified online preprocessing: {split} track {row.track_id}", flush=True)
    return {
        "status": "passed", "dataset_path": str(directory), "rows": len(data.manifest),
        "manifest_sha256": file_hash(directory / "manifest.parquet"),
        "features_complete_sha256": file_hash(directory / "features-complete.json"),
        "checked_artifact_hashes": len(marker["files"]), "checked_mel_caches": len(data.manifest),
        "split_counts": split_counts, "numeric_shape": list(data.numeric.shape),
        "numeric_finite": True, "schema_hash": canonical_schema["hash"], "train_only_vocab_equal": True,
        "numeric_stat_reference_dtype": str(raw.dtype),
        "numeric_stat_reference_policy": "Preserve stored raw T148 dtype for median/mean/std, matching extract.py",
        "mel_stat_accumulator_dtype": "float64",
        "train_numeric_stat_max_abs_errors": numeric_errors, "train_mel_stat_max_abs_errors": mel_errors,
        "train_valid_mel_frames": int(mel_count), "comparison_absolute_tolerance": 1e-6,
        "online_checks": online_checks, "test_model_evaluation_performed": False,
        "wall_seconds": time.perf_counter() - started,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset ID under data/processed, or an existing directory")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-rows", type=int, default=1000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new verification report path")
    directory = Path(args.dataset)
    if not directory.is_dir():
        directory = Path("data/processed") / args.dataset
    try:
        result = verify(directory, args.expected_rows)
    except Exception as exc:
        write_json(args.output, {"status": "failed", "dataset_path": str(directory),
                                 "error_type": type(exc).__name__, "error": str(exc)})
        raise
    write_json(args.output, result)
    print(f"Verification passed: {args.output}", flush=True)


if __name__ == "__main__":
    main()
