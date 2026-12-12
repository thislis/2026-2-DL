"""Input verification and reusable prediction artifacts for FMA comparison studies."""

import numpy as np
import pandas as pd

from .common import file_hash, load_json, write_json


def save_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    write_json(temp, value)
    temp.replace(path)


def pin_settings(path, expected):
    if path.exists():
        if load_json(path) != expected:
            raise ValueError(f"저장된 실험 설정이 다릅니다. 다른 --output 경로를 지정하세요: {path}")
    else:
        save_json(path, expected)


def read_metadata(dataset, packed):
    manifest = dataset / "manifest.parquet"
    marker = dataset / "features-complete.json"
    reference = dataset / "reference-label-spec.json"
    hashes = {"manifest": file_hash(manifest), "features": file_hash(marker), "labels": file_hash(reference)}
    provenance = load_json(dataset / "provenance.json")
    if (hashes["manifest"] != provenance["manifest_sha256"]
            or hashes["labels"] != provenance["augmentation"]["label_spec_sha256"]):
        raise ValueError("manifest 또는 고정 등급 명세가 데이터셋 생성 기록과 다릅니다.")
    signature = {"manifest": hashes["manifest"], "features": hashes["features"]}
    if (packed / "source.json").is_file() and load_json(packed / "source.json") != signature:
        raise ValueError("연속 Mel 캐시가 현재 manifest·특성 완료 기록과 다릅니다.")
    frame = pd.read_parquet(manifest).reset_index(drop=True)
    label_spec = load_json(reference)
    cutoffs = np.asarray(label_spec["cutoffs"])
    if (label_spec["equal_at_cutoff"] != "upper" or cutoffs.shape != (8,)
            or not np.all(np.diff(cutoffs) > 0)
            or not np.array_equal(frame.stanine_grade, 1 + np.searchsorted(cutoffs, frame.listens, side="right"))):
        raise ValueError("manifest의 등급이 고정 라벨 명세와 다릅니다.")
    if load_json(marker)["rows"] != len(frame):
        raise ValueError("manifest와 완료된 특성의 곡 수가 다릅니다.")
    return frame, hashes


def evaluate(inputs, checkpoint, evaluation_ids, seed, condition):
    from music_popularity.fma.imbalance_training import predict_condition

    directory = checkpoint.parent
    path = directory / "predictions.csv"
    receipt = directory / "evaluated.json"
    digest = file_hash(checkpoint)
    if path.is_file() and receipt.is_file():
        saved = load_json(receipt)
        if saved["best"] == digest and saved["predictions"] == file_hash(path):
            return pd.read_csv(path, float_precision="round_trip")
    parts = []
    for split, ids in evaluation_ids.items():
        pred = predict_condition(inputs, checkpoint, ids, split=split).rename(columns={"grade": "actual_grade"})
        if pred.track_id.duplicated().any() or set(pred.track_id) != set(ids):
            raise ValueError(f"예측 결과 곡 ID 불일치: {condition}, {split}")
        parts.append(pred.assign(seed=seed, condition=condition, split=split))
    predictions = pd.concat(parts, ignore_index=True)
    temp = path.with_suffix(".csv.tmp")
    predictions.to_csv(temp, index=False)
    temp.replace(path)
    save_json(receipt, {"best": digest, "predictions": file_hash(path)})
    return predictions
