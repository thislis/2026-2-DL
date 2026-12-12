"""Select a paired CNN+FT comparison from validation only. Testing is opt-in."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from music_popularity.fma.artist_moe_data import load_frame, read_history
from music_popularity.fma.artist_moe_training import FusionRows, predict, save_reports
from music_popularity.fma.common import file_hash, load_json, new_directory, object_hash, write_json
from music_popularity.fma.models.artist_moe import ArtistMoE


TRACKS = ["track_id", "source", "genre", "stanine_grade", "listens"]
PAIRED = ("dataset_sha256", "manifest_sha256", "names_sha256", "selection")
BUDGET = ("epochs", "draws_per_epoch", "batch_size", "large_fraction", "early_stopping")


def load_run(path):
    protocol = load_json(path / "protocol.json")
    config = protocol["config"]
    frame = pd.read_parquet(path / "validation-predictions.parquet")
    if (frame.empty or frame.track_id.duplicated().any() or frame[TRACKS].isna().any().any()
            or not frame.split.eq("validation").all() or not frame.seed.eq(config["seed"]).all()
            or not frame.condition.eq(protocol["condition"]).all()
            or not frame.stanine_grade.between(1, 8).all()
            or not np.isfinite(frame.prediction).all() or frame.prediction.lt(0).any()):
        raise ValueError(f"Invalid validation predictions in {path}")
    error = (frame.prediction - frame.listens).abs()
    medium = error[frame.source == "Medium"].mean()
    high = error[frame.stanine_grade >= 7].mean()
    if not np.isfinite(high) or not np.isclose(medium, protocol["best_medium_mae"], rtol=1e-7):
        raise ValueError(f"Invalid groups or validation score in {path}")
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    if (checkpoint["step"] != protocol["best_step"]
            or checkpoint["model_args"] != protocol["model_args"]
            or checkpoint["history_stats"] != protocol["history_stats"] or not checkpoint["model"]):
        raise ValueError(f"Checkpoint and protocol disagree in {path}")
    return dict(path=path, protocol=protocol, checkpoint=checkpoint,
                tracks=frame[TRACKS].sort_values("track_id").reset_index(drop=True),
                scores={"medium_mae": float(medium), "high_mae": float(high)})


def select(baseline, candidate, *, final_test=False):
    ref, other = baseline["protocol"], candidate["protocol"]
    if any(meta["config"]["seed"] != 42 for meta in (ref, other)):
        raise ValueError("Expected one seed-42 run per condition")
    if (any(ref[k] != other[k] for k in PAIRED)
            or any(ref["config"][k] != other["config"][k] for k in BUDGET)
            or not baseline["tracks"].equals(candidate["tracks"])):
        raise ValueError("Different validation tracks, targets, datasets, budgets or early stopping")
    if ref["history_sha256"] and other["history_sha256"] and ref["history_sha256"] != other["history_sha256"]:
        raise ValueError("History tables differ between paired conditions")

    def describe(run):
        meta = run["protocol"]
        return dict(path=run["path"], condition=meta["condition"], best_step=meta["best_step"],
                    completed_epochs=meta["completed_epochs"], model_sha256=file_hash(run["path"] / "model.pt"),
                    **run["scores"])

    base, compared = describe(baseline), describe(candidate)
    improved = compared["medium_mae"] < base["medium_mae"] and compared["high_mae"] <= base["high_mae"]
    return dict(selected="candidate" if improved else "baseline", baseline=base, candidate=compared,
                final_test=final_test, seed=42, manifest_sha256=ref["manifest_sha256"],
                budget={key: ref["config"][key] for key in BUDGET},
                rule="Lower Medium MAE and no higher grade 7-8 MAE")


def markdown(report):
    labels = {"baseline": "기준", "candidate": "후보"}
    lines = ["# FMA 검증 결과에 따른 모델 선택", "",
             f"**{labels[report['selected']]} 모델을 선택했다.** 시드 42에서 Medium 검증 MAE가 줄고 "
             "전체 검증 7~8등급 MAE가 늘지 않을 때 후보를 채택한다. "
             "각 조건은 전체 검증 RMSE-log 기준으로 저장된 체크포인트를 사용한다.", "",
             "| 구분 | 조건 | 학습 epoch 수 | 선택 step | Medium MAE(회) | 7~8등급 MAE(회) |",
             "|---|---|---:|---:|---:|---:|"]
    for key, label in labels.items():
        arm = report[key]
        lines.append(f"| {label} | `{arm['condition']}` | {arm['completed_epochs']} | {arm['best_step']} | "
                     f"{arm['medium_mae']:.2f} | {arm['high_mae']:.2f} |")
    lines.extend(["", "선택을 마친 뒤의 테스트 결과는 `test-metrics.csv`에 기록했다."
                  if report["final_test"] else "테스트 분할은 열지 않았다.", ""])
    return "\n".join(lines)


def evaluate_test(baseline, candidate, output, device, test_history):
    """Use fitted transforms and frozen checkpoints only, after the selection is fixed."""
    protocol = baseline["protocol"]
    dataset = Path(protocol["config"]["dataset"])
    if (file_hash(dataset / "dataset.json") != protocol["dataset_sha256"]
            or file_hash(dataset / "manifest.parquet") != protocol["manifest_sha256"]):
        raise ValueError("Dataset changed since training")
    frame, names = load_frame(dataset, include_test=True)
    valid = frame.loc[frame.split == "validation", TRACKS].sort_values("track_id").reset_index(drop=True)
    if object_hash(names) != protocol["names_sha256"] or not valid.equals(baseline["tracks"]):
        raise ValueError("Training schema or validation tracks changed")
    test = frame.loc[frame.split == "test"]
    predictions = []
    for role, run in (("baseline", baseline), ("candidate", candidate)):
        meta, checkpoint = run["protocol"], run["checkpoint"]
        cfg = meta["config"]
        if cfg["history_mode"] != "none" and test_history is None:
            if file_hash(cfg["history"]) != meta["history_sha256"]:
                raise ValueError("History changed since training. Supply --test-history for a new table")
        table = read_history(test_history or cfg.get("history"), cfg["history_mode"])
        data = FusionRows(test, cfg, table, checkpoint["history_stats"])
        model = ArtistMoE(**checkpoint["model_args"])
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        if device.type == "cuda":
            model.to(memory_format=torch.channels_last)
        predictions.append(predict(model, data, cfg, f"{role}-{meta['condition']}", device))
    save_reports(output, pd.concat(predictions, ignore_index=True), "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final-test", action="store_true", help="Evaluate both frozen seed-42 conditions")
    parser.add_argument("--test-history", type=Path, help="History table including the test tracks")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.test_history is not None and not args.final_test:
        parser.error("--test-history requires --final-test")
    with new_directory(args.output) as output:
        baseline = load_run(args.baseline)
        candidate = load_run(args.candidate)
        report = select(baseline, candidate, final_test=args.final_test)
        if args.final_test:
            report.update(test_history=args.test_history, device=args.device,
                          test_history_sha256=file_hash(args.test_history) if args.test_history else None)
        write_json(output / "selection.json", report)
        (output / "selection.md").write_text(markdown(report), encoding="utf-8")
        if args.final_test:
            evaluate_test(baseline, candidate, output, torch.device(args.device), args.test_history)
        print(markdown(report))


if __name__ == "__main__":
    main()
