"""Calibrate and audit the frozen fusion model on disjoint groups of FMA artists."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from music_popularity.fma.inference.bundle import file_hash, load_bundle
from music_popularity.fma.inference.intervals import (
    artist_balanced_radius, bundle_signature, count_bounds,
)
from music_popularity.fma.training import ProcessedDataset, _TorchDataset


def group_partition(manifest):
    test = manifest.loc[manifest.split.eq("test")]
    if test.artist_id.isna().any() or test.artist_id.le(0).any():
        raise ValueError("구간 보정에는 확인된 아티스트 ID가 필요합니다.")
    artists = set(test.artist_id)
    if artists.intersection(manifest.loc[~manifest.split.eq("test"), "artist_id"]):
        raise ValueError("학습·모델 선택과 구간 평가 사이에 아티스트가 겹칩니다.")
    def order(artist):
        return sha256(f"fma-interval-v1:{artist}".encode()).hexdigest()
    groups = sorted(artists, key=order)
    return test.artist_id.isin(groups[:len(groups) // 2]).to_numpy()


def metrics(rows, radius):
    low, high = count_bounds(rows.predicted_log, radius)
    hit = (low <= rows.listens) & (rows.listens <= high)
    k = int(np.ceil(0.1 * len(rows)))
    top = rows.sort_values(["listens", "track_id"], ascending=[False, True]).head(k)
    return {"tracks": len(rows), "artists": int(rows.artist_id.nunique()),
            "coverage": float(hit.mean()),
            "artist_mean_coverage": float(hit.groupby(rows.artist_id).mean().mean()),
            "mean_width_count": float(np.mean(high - low)),
            "median_width_count": float(np.median(high - low)),
            "top_decile_tracks": k, "top_decile_coverage": float(hit.loc[top.index].mean())}


def calibrate(data_dir, bundle_dir, device, batch_size):
    bundle = load_bundle(bundle_dir, device=device)
    if bundle.kind != "fusion":
        raise ValueError("이 보정 실험은 오디오와 음향 통계를 결합한 모델용입니다.")
    if file_hash(data_dir / "manifest.parquet") != bundle.metadata["dataset_sha256"]:
        raise ValueError("학습한 데이터와 보정용 데이터의 manifest가 다릅니다.")
    for name in ("stats.npz", "genre_vocab.json", "feature_schema.json", "preprocess.json"):
        if file_hash(data_dir / name) != bundle.manifest["files"][name]:
            raise ValueError(f"추론 번들과 데이터의 전처리 자원이 다릅니다: {name}")
    data = ProcessedDataset(data_dir)
    in_calibration = group_partition(data.manifest)
    indices = data.indices("test")
    rows = data.manifest.iloc[indices][["track_id", "artist_id", "listens"]].copy()
    if not np.all(data.genres[indices] > 0):
        raise ValueError("테스트곡의 원래 장르를 확인하세요.")
    dataset = _TorchDataset(data, indices, data.genres, use_mel=True)
    predictions = {"known_genre": [], "unknown_genre": []}
    model = bundle.model
    with torch.inference_mode():
        for mel, numeric, genre, mask, _ in DataLoader(dataset, batch_size=batch_size):
            embedding = model.audio_encoder(mel.to(device), mask.to(device))
            numeric, genre = numeric.to(device), genre.to(device)
            for condition, ids in (("known_genre", genre), ("unknown_genre", torch.zeros_like(genre))):
                output = model.forward_from_embeddings(embedding, numeric, ids)
                predictions[condition].extend(output.cpu().tolist())

    coverage = 0.90
    result = {"version": 1, "model_id": bundle.model_id,
              "bundle_signature": bundle_signature(bundle.manifest),
              "target_coverage": coverage,
              "method": "hierarchical_absolute_log_residual",
              "split": "official_test_by_artist_sha256_fma-interval-v1",
              "calibration_tracks": int(in_calibration.sum()),
              "calibration_artists": int(rows.loc[in_calibration, "artist_id"].nunique()),
              "modes": {}}
    for name, outputs in predictions.items():
        rows["predicted_log"] = outputs
        subset = rows.loc[in_calibration]
        residuals = abs(np.log1p(subset.listens) - subset.predicted_log)
        radius = artist_balanced_radius(residuals, subset.artist_id, coverage)
        result["modes"][name] = {"radius": radius,
                                 "evaluation": metrics(rows.loc[~in_calibration], radius)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fma-medium-v1"))
    parser.add_argument("--bundle", type=Path, default=Path("models/fma/fusion-s42"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("configs/improve-performance/fusion-s42-intervals.json"))
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(2)
    result = calibrate(args.data, args.bundle, args.device, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        pending = Path(scratch) / "profile.json"
        pending.write_text(body, encoding="utf-8")
        pending.replace(args.output)
    print(body, flush=True)


if __name__ == "__main__":
    main()
