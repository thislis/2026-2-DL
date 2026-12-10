"""Train stanine and play-count models under all eight FMA genre-imbalance conditions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from filelock import FileLock

from music_popularity.fma.common import file_hash, load_config, load_json, object_hash, write_json
from music_popularity.fma.imbalance_data import prepare_cohorts


# Plan order. Fields are outlier removal, weighted training sampler, genre cap.
CONDITIONS = {
    1: (False, False, False),
    2: (True, False, False),
    3: (False, True, False),
    4: (False, False, True),
    5: (True, True, False),
    6: (True, False, True),
    7: (False, True, True),
    8: (True, True, True),
}
DEFAULT_CONFIG = Path("configs/fma-genre-imbalance/study.toml")
TASKS = ("stanine", "listens")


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


def run(args):
    settings = load_config(args.config)
    dataset = Path(settings["dataset"])
    packed = Path(settings["packed_mels"])
    output = args.output or Path(settings["output"])
    seeds = args.seeds or settings["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("학습 seed는 중복 없는 0~2^32−1 범위 정수여야 합니다.")
    frame, hashes = read_metadata(dataset, packed)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "study.lock"), timeout=0):
        study_path = output / "study.json"
        if study_path.exists() and load_json(study_path).get("evaluation_protocol") != "full_original_splits":
            raise ValueError("이전 평가 방식으로 만든 결과가 있습니다. 다른 --output 경로를 지정하세요.")
        pin_settings(output / "inputs.json", {"hashes": hashes, "cohort_seed": settings["cohort_seed"]})
        cohorts, common = prepare_cohorts(frame, output / "cohorts", seed=settings["cohort_seed"])
        evaluation_ids = {}
        for split in ("validation", "test"):
            original = np.flatnonzero(frame.split.eq(split))
            if not np.array_equal(common[split], original) or any(
                not np.array_equal(cohort[split], original) for cohort in cohorts.values()
            ):
                raise ValueError(f"{split} 곡 목록이 원본 분할과 다릅니다.")
            evaluation_ids[split] = frame.track_id.to_numpy()[original]
        for label, key in (("기준선", (False, False)), ("이상치 제거", (True, False)),
                           ("상한 단독", (False, True)), ("이상치 제거 후 상한", (True, True))):
            print(f"{label} 학습곡: {len(cohorts[key]['training']):,}", flush=True)
        print("고정 평가곡", {split: len(ids) for split, ids in evaluation_ids.items()}, flush=True)
        print(f"실험 구성: (등급 8조건 + 누적 재생 수 8조건) × {len(seeds)}개 seed, 총 {16 * len(seeds)}회", flush=True)
        if args.prepare_only:
            return
        if any(len(rows) == 0 for rows in evaluation_ids.values()) or any(
            len(cohort["training"]) == 0 for cohort in cohorts.values()
        ):
            raise ValueError("학습을 위해 각 조건의 학습곡과 원본 검증·테스트곡이 한 곡 이상 필요합니다.")

        import torch
        from music_popularity.fma.imbalance_report import write_comparison
        from music_popularity.fma.imbalance_training import ExperimentInputs, fit_condition

        device = args.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA를 사용할 수 없습니다. CPU에서 실행하려면 --device cpu를 지정하세요.")
        # The original study signature identifies otherwise identical, reusable stanine checkpoints.
        stanine_config = {"schema_version": 2, "evaluation_protocol": "full_original_splits",
                          "dataset": dataset.name, "hashes": hashes, "cohort_seed": settings["cohort_seed"],
                          "cohorts_sha256": file_hash(output / "cohorts/cohorts.json"),
                          "seeds": seeds, "device": device, "architecture": settings["architecture"],
                          "training": settings["training"], "torch": str(torch.__version__)}
        config = {**stanine_config, "schema_version": 3, "tasks": {
            "stanine": {"target": "stanine_grade", "loss": "ordinal_bce", "selection": "validation_macro_genre_mae"},
            "listens": {"target": "log1p(listens)", "loss": "log_mse", "selection": "validation_rmse_log"},
        }}
        if study_path.exists() and load_json(study_path) == stanine_config:
            save_json(study_path, config)
        else:
            pin_settings(study_path, config)
        signatures = {"stanine": object_hash(stanine_config), "listens": object_hash(config)}
        inputs = ExperimentInputs(dataset, frame, output, device, hashes, packed_dir=packed)
        draws = len(cohorts[False, False]["training"])
        ids = frame.track_id.to_numpy()
        selected = []
        for seed in seeds:
            seed_directory = output / f"seed-{seed}"
            for number, (outlier, weighted, cap) in CONDITIONS.items():
                cohort = cohorts[outlier, cap]
                for task in TASKS:
                    task_root = seed_directory if task == "stanine" else seed_directory / task
                    print(f"seed {seed}, {task}, 조건 {number}/8, {device}", flush=True)
                    best = fit_condition(
                        inputs, task_root / f"condition-{number:02d}", task=task, condition=str(number),
                        train_ids=ids[cohort["training"]], common_validation_ids=evaluation_ids["validation"],
                        weighted=weighted, seed=seed, draws_per_epoch=draws, architecture=config["architecture"],
                        training=config["training"], experiment_hash=signatures[task],
                    )
                    selected.append((task, best, seed, number))

        # Publish the full validation selection before reading any test predictions.
        save_json(output / "selection.json", {"study": object_hash(config), "checkpoints": {
            str(best.relative_to(output)): file_hash(best) for _, best, _, _ in selected}})
        predictions = {task: [] for task in TASKS}
        for task, best, seed, number in selected:
            predictions[task].append(evaluate(inputs, best, evaluation_ids, seed, number))
        report = write_comparison(pd.concat(predictions["stanine"], ignore_index=True), output,
                                  regression_predictions=pd.concat(predictions["listens"], ignore_index=True),
                                  dataset_name=dataset.name, manifest=frame, cohorts=cohorts)
        print(f"비교 보고서: {report}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, help="Separate study output directory")
    parser.add_argument("--prepare-only", action="store_true", help="Write cohort metadata and exit before training")
    parser.add_argument("--seeds", type=int, nargs="+", help="Training seeds; default 42")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
