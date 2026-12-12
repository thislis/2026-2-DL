"""Compare six FMA training cohorts on stanine grades and play counts."""

import argparse
from pathlib import Path

import pandas as pd
from filelock import FileLock

from music_popularity.fma.common import file_hash, load_config, load_json, object_hash
from music_popularity.fma.level9_data import prepare_cohorts
from music_popularity.fma.study_io import evaluate, pin_settings, read_metadata, save_json


DEFAULT_CONFIG = Path("configs/level9-get-out/study.toml")
TASKS = ("stanine", "listens")


def save_cohorts(output, cohorts, evaluation_ids):
    directory = output / "cohorts"
    directory.mkdir(exist_ok=True)
    records = {str(number): cohort for number, cohort in cohorts.items()}
    pin_settings(directory / "cohorts.json", records)
    pin_settings(directory / "evaluation-ids.json", evaluation_ids)
    rows = []
    for number, cohort in cohorts.items():
        row = {"condition": number, "mode": cohort["mode"], "include_experimental": cohort["include_experimental"],
               "status": cohort["status"], "reason": cohort["reason"], "train_ids_sha256": cohort["train_ids_sha256"]}
        row.update({name: value for name, value in cohort["summary"].items() if not isinstance(value, dict)})
        rows.append(row)
        print(f"{number}. {cohort['mode']} (Experimental={cohort['include_experimental']}): "
              f"{row['tracks']:,}곡" + (f" · {row['reason']}" if row["reason"] else ""), flush=True)
    temp = directory / "summary.csv.tmp"
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(directory / "summary.csv")


def train_and_evaluate(settings, output, dataset, packed, frame, hashes, cohorts, evaluation_ids, device):
    import torch
    from music_popularity.fma.imbalance_inputs import ExperimentInputs
    from music_popularity.fma.imbalance_training import fit_condition
    from music_popularity.fma.level9_report import write_comparison

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA를 사용할 수 없습니다. CPU 실행은 --device cpu로 지정하세요.")

    seed = settings["seed"]
    training = settings["training"]
    if not isinstance(training.get("early_stopping"), dict) or not training["early_stopping"]:
        raise ValueError("이 실험의 training.early_stopping 설정이 필요합니다.")
    draws = int(frame.split.eq("training").sum())
    config = {
        "study": "level9-get-out", "schema_version": 1, "dataset": dataset.name,
        "hashes": hashes, "cohorts_sha256": file_hash(output / "cohorts/cohorts.json"),
        "evaluation_ids_sha256": object_hash(evaluation_ids), "tasks": list(TASKS),
        "seed": seed, "draws_per_epoch": draws, "unknown_unseen_genres": True,
        "training": training, "architecture": settings["architecture"],
        "device": device, "torch": str(torch.__version__),
    }
    pin_settings(output / "study.json", config)
    signature = object_hash(config)
    inputs = ExperimentInputs(dataset, frame, output, device, hashes, packed_dir=packed)
    selected = {}
    for number, cohort in cohorts.items():
        if cohort["status"] != "ready":
            continue
        for task in TASKS:
            directory = output / f"seed-{seed}" / task / f"condition-{number:02d}"
            print(f"seed {seed} · {task} · 조건 {number} · {device}", flush=True)
            selected[task, number] = fit_condition(
                inputs, directory, condition=str(number), task=task, train_ids=cohort["train_ids"],
                common_validation_ids=evaluation_ids["validation"], weighted=False, seed=seed,
                draws_per_epoch=draws, architecture=config["architecture"], training=training,
                experiment_hash=signature, unknown_unseen_genres=True,
            )

    # Freeze all validation selections before evaluating any model on the test set.
    save_json(output / "selection.json", {
        "study": signature,
        "checkpoints": {str(path.relative_to(output)): file_hash(path) for path in selected.values()},
        "unavailable": {str(n): c["reason"] for n, c in cohorts.items() if c["status"] != "ready"},
    })
    predictions = {task: [] for task in TASKS}
    costs = []
    for (task, number), checkpoint in selected.items():
        selection = load_json(checkpoint.parent / "selection.json")
        costs.append({"task": task, "condition": number, "seed": seed, "selected_epoch": selection["epoch"],
                      "stop_epoch": selection["completed_epochs"], "optimizer_steps": selection["optimizer_steps"],
                      "elapsed_seconds": selection["elapsed_seconds"], "stop_reason": selection["stop_reason"]})
        predictions[task].append(evaluate(inputs, checkpoint, evaluation_ids, seed, number))
    return write_comparison(
        pd.concat(predictions["stanine"], ignore_index=True), output,
        regression_predictions=pd.concat(predictions["listens"], ignore_index=True), run_costs=pd.DataFrame(costs),
        test_manifest=frame.loc[frame.split.eq("test")], dataset_name=dataset.name,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, help="Override the study output directory")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare the six cohorts without training")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args(argv)
    settings = load_config(args.config)
    dataset = Path(settings["dataset"])
    packed = Path(settings["packed_mels"])
    output = args.output or Path(settings["output"])
    frame, hashes = read_metadata(dataset, packed)
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / "study.lock"), timeout=0):
        pin_settings(output / "inputs.json", {"study": "level9-get-out", "hashes": hashes, "cohort_seed": 42})
        cohorts = prepare_cohorts(frame)
        evaluation_ids = {split: frame.loc[frame.split.eq(split), "track_id"].tolist()
                          for split in ("validation", "test")}
        save_cohorts(output, cohorts, evaluation_ids)
        ready = sum(cohort["status"] == "ready" for cohort in cohorts.values())
        print(f"검증 {len(evaluation_ids['validation']):,}곡 · 테스트 {len(evaluation_ids['test']):,}곡 · "
              f"seed {settings['seed']} · {ready}조건 × 2과제 = {ready * 2}회 학습 대상", flush=True)
        if args.prepare_only:
            return
        report = train_and_evaluate(settings, output, dataset, packed, frame, hashes, cohorts, evaluation_ids, args.device)
        print(f"비교 보고서: {report}", flush=True)


if __name__ == "__main__":
    main()
