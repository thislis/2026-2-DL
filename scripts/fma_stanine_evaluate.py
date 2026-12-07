"""Select the ordinal model on validation, then compare fixed runs on the same test tracks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from music_popularity.fma.common import file_hash, load_json, write_json


STUDY = Path("runs/fma-stanine-rankit")
MANIFEST = Path("data/processed/fma-medium-v1/manifest.parquet")
MAPE_RUNS = Path("runs/fma-similar-tracks")
SEEDS = (42, 2026, 3407)
VARIANTS = ("audio", "neighbors")
BASELINES = ("median", "mape")


def grade_metrics(truth, predicted, score):
    """Integer grade errors and top-decile retrieval, with ties broken by track ID."""
    grade = truth.grade.to_numpy()
    predicted = np.asarray(predicted)
    score = np.asarray(score)
    if predicted.shape != grade.shape or score.shape != grade.shape or not len(grade):
        raise ValueError("Each track needs one grade and one ranking score")
    if not np.isin(predicted, np.arange(1, 10)).all() or not np.isfinite(score).all():
        raise ValueError("Expected integer grades 1–9 and finite ranking scores")
    cm = confusion_matrix(grade, predicted, labels=np.arange(1, 10))
    actual_top, predicted_top, hits = int(cm[8].sum()), int(cm[:, 8].sum()), int(cm[8, 8])
    k = (len(grade) + 9) // 10
    ids = truth.index.to_numpy()
    top_scores = np.lexsort((ids, -score))[:k]
    top_listens = np.lexsort((ids, -truth.listens.to_numpy()))[:k]
    return {
        "tracks": len(grade), "grade_mae": float(np.abs(predicted - grade).mean()),
        "macro_f1": float(f1_score(grade, predicted, labels=np.arange(1, 10), average="macro", zero_division=0)),
        "grade9_actual": actual_top, "grade9_predicted": predicted_top, "grade9_hits": hits,
        "grade9_recall": hits / actual_top if actual_top else None,
        "grade9_precision": hits / predicted_top if predicted_top else None,
        "top_k": k, "top_decile_recall": len(np.intersect1d(top_scores, top_listens)) / k,
        "predicted_counts": cm.sum(axis=0).tolist(), "confusion_matrix": cm.tolist(),
    }


def read_aligned(path, reference):
    frame = pd.read_csv(path).set_index("track_id", verify_integrity=True)
    if len(frame) != len(reference) or not reference.index.isin(frame.index).all():
        raise ValueError(f"Prediction cohort differs from the official split: {path}")
    frame = frame.loc[reference.index]
    if not np.array_equal(frame[["artist_id", "listens"]], reference[["artist_id", "listens"]]):
        raise ValueError(f"Prediction targets or artists differ from the official manifest: {path}")
    return frame


def evaluate_split(manifest, cutoffs, split, study, mape_runs=None):
    ref = manifest.loc[manifest.split.eq(split), ["artist_id", "listens"]].copy().sort_index()
    ref["grade"] = 1 + np.searchsorted(cutoffs, ref.listens, side="right")
    constant = np.full(len(ref), 5)
    rows = [{"variant": "median", "seed": None, **grade_metrics(ref, constant, constant)}]
    for seed in SEEDS:
        name = f"predictions-{split}.csv"
        if mape_runs is not None:
            old = read_aligned(mape_runs / f"s{seed}-audio" / name, ref).predicted_count.to_numpy()
            rows.append({"variant": "mape", "seed": seed,
                         **grade_metrics(ref, 1 + np.searchsorted(cutoffs, old, side="right"), old)})
        for variant in VARIANTS:
            path = study / f"s{seed}-{variant}" / name
            frame = read_aligned(path, ref)
            if not np.array_equal(frame.grade, ref.grade):
                raise ValueError(f"Stanine labels differ from the study's training cutoffs: {path}")
            rows.append({"variant": variant, "seed": seed, **grade_metrics(ref, frame.predicted_grade, frame.score)})
    means = {}
    for variant in (*BASELINES, *VARIANTS):
        group = [row for row in rows if row["variant"] == variant]
        if not group:
            continue
        means[variant] = {}
        for metric in ("grade_mae", "macro_f1", "grade9_recall", "grade9_precision", "top_decile_recall"):
            values = [row[metric] for row in group]
            means[variant][metric] = float(np.mean(values)) if all(v is not None for v in values) else None
    return {"by_seed": rows, "seed_mean": means}


def choose_variant(means):
    return min(VARIANTS, key=lambda name: (means[name]["grade_mae"], -means[name]["macro_f1"], VARIANTS.index(name)))


def publish(path, payload):
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        write_json(tmp, payload)
        tmp.replace(path)


def write_report(path, report):
    names = {"median": "중앙값 5등급", "mape": "기존 MAPE 회귀 → 등급",
             "audio": "A · 음원", "neighbors": "B · 음원과 유사곡"}
    validation, test = report["validation"], report["test"]
    selected = report["selection"]["variant"]
    rows = test["by_seed"]
    representative = next(row for row in rows if row["variant"] == selected and row["seed"] == 42)
    def percent(value):
        return "해당 없음" if value is None else f"{value * 100:.2f}%"

    lines = [
        "# FMA 스테나인 인기 등급 실험 결과", "",
        f"검증곡에서 선택한 조건은 **{names[selected]}**이고, 대표 추론 모델은 **seed 42**이다. "
        "기대 등급이 높은 곡의 순위와 실제 9등급 판정은 서로 다른 지표로 평가했다.", "",
        "## 모델별 비교", "",
        "FMA Medium v1의 공식 학습 18,002곡, 검증 2,189곡, 테스트 2,242곡을 사용했다. "
        "A·B 모두 Mel, T148, 장르를 입력으로 CNN·FT 전체를 미세조정했다. B에는 유사곡 재생 수 절사평균, "
        "90% 분위수, 이웃 수를 추가했다. 같은 검증곡의 등급 MAE로 체크포인트를 선택했다. "
        "테스트 분할은 이전 버전에서도 평가에 사용했다.", "",
        "아래는 개별 seed(42·2026·3407)의 지표를 평균한 값이다. 중앙값 기준선은 한 번 계산했다. "
        "9등급 정밀도는 예측한 9등급이 없는 seed가 있을 때 ‘해당 없음’으로 표시한다. "
        "순위 상위 10%는 실제 재생 수가 많은 225곡과 모델 점수가 높은 225곡의 일치율이다. "
        "중앙값 기준선에서 동점은 트랙 ID 순이다.", "",
        "| 모델 | 검증 등급 MAE ↓ | 테스트 등급 MAE ↓ | macro-F1 ↑ | 9등급 재현율 ↑ | 9등급 정밀도 ↑ | 순위 상위 10% 재현율 ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in names:
        v, t = validation["seed_mean"][variant], test["seed_mean"][variant]
        lines.append(f"| {names[variant]} | {v['grade_mae']:.3f} | {t['grade_mae']:.3f} | {t['macro_f1']:.3f} "
                     f"| {percent(t['grade9_recall'])} | {percent(t['grade9_precision'])} | {percent(t['top_decile_recall'])} |")
    a, b = test["seed_mean"]["audio"], test["seed_mean"]["neighbors"]
    lines += ["", f"동일한 순서형 학습에서 유사곡 통계를 추가한 B−A의 테스트 등급 MAE 차이는 "
              f"{b['grade_mae'] - a['grade_mae']:+.3f}등급, macro-F1 차이는 {b['macro_f1'] - a['macro_f1']:+.3f}다. "
              "기존 MAPE 모델과 비교할 때는 출력 목표와 인코더 학습 여부가 함께 달라졌다.", "",
              "## seed별 테스트 결과", "",
              "| 모델 | seed | 등급 MAE | macro-F1 | 실제 9등급 | 예측 9등급 | 9등급 적중 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {names[row['variant']]} | {row['seed'] or '–'} | {row['grade_mae']:.3f} "
                     f"| {row['macro_f1']:.3f} | {row['grade9_actual']} | {row['grade9_predicted']} | {row['grade9_hits']} |")
    lines += ["", "## 대표 모델의 혼동행렬", "",
              "행은 실제 등급, 열은 예측 등급이다. 대각선 오른쪽은 과대예측, 왼쪽은 과소예측이다.", "",
              "| 실제 등급 / 예측 등급 | " + " | ".join(str(k) for k in range(1, 10)) + " |",
              "|---|" + "---:|" * 9]
    for k, counts in enumerate(representative["confusion_matrix"], 1):
        lines.append(f"| {k} | " + " | ".join(map(str, counts)) + " |")
    lines += ["", "등급은 FMA 카탈로그 수집 시점의 상대적 재생 규모다. "
              "8·9등급은 학습곡 기준 상위 약 10.6%이고, 9등급은 9,272회 이상이다. "
              "GUI에 표시되는 횟수 범위는 예측 등급의 정의다.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text("\n".join(lines), encoding="utf-8")
        tmp.replace(path)


def evaluate(phase, study, manifest_path, mape_runs):
    label_path = study / "label-spec.json"
    spec = load_json(label_path)
    cutoffs = np.asarray(spec["cutoffs"])
    manifest_sha = file_hash(manifest_path)
    if (cutoffs.shape != (8,) or not np.all(np.diff(cutoffs) > 0)
            or spec["dataset_sha256"] != manifest_sha):
        raise ValueError("Invalid grade cutoffs or incompatible official manifest")
    manifest = pd.read_parquet(manifest_path, columns=["track_id", "artist_id", "listens", "split"])
    manifest = manifest.set_index("track_id", verify_integrity=True)
    validation = evaluate_split(manifest, cutoffs, "validation", study, mape_runs if phase == "test" else None)
    variant = choose_variant(validation["seed_mean"])
    model_hashes, val_hashes = {}, {}
    for seed in SEEDS:
        for name in VARIANTS:
            run = f"s{seed}-{name}"
            config = load_json(study / run / "config.json")
            if (config["seed"] != seed or config["variant"] != name or config["dataset_sha256"] != manifest_sha
                    or not np.array_equal(config["cutoffs"], cutoffs)):
                raise ValueError(f"Incompatible ordinal run: {run}")
            model_hashes[run] = file_hash(study / run / "model.pt")
            val_hashes[run] = file_hash(study / run / "predictions-validation.csv")
    selected = {"variant": variant, "seed": 42, "run": f"s42-{variant}", "seeds": list(SEEDS),
                "dataset_sha256": manifest_sha, "label_spec_sha256": file_hash(label_path),
                "model_sha256": model_hashes, "validation_sha256": val_hashes,
                "validation_means": {k: validation["seed_mean"][k] for k in VARIANTS}}
    selection_file = study / "selection.json"
    if selection_file.exists() and load_json(selection_file) != selected:
        raise ValueError("Published selection differs from the current validation inputs")
    if phase == "select":
        publish(study / "validation.json", validation)
        if not selection_file.exists():
            publish(selection_file, selected)
        return selection_file
    if not selection_file.exists():
        raise ValueError("Run the validation selection before evaluating test predictions")
    test = evaluate_split(manifest, cutoffs, "test", study, mape_runs)
    destination = study / "evaluation.json"
    publish(destination, {"selection": selected, "validation": validation, "test": test})
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "test"])
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--mape-runs", type=Path, default=MAPE_RUNS)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--report", type=Path, help="Write a Korean Markdown report from the final test evaluation")
    args = parser.parse_args()
    if args.report and args.phase != "test":
        parser.error("--report is available for the test phase")
    destination = evaluate(args.phase, args.study, args.manifest, args.mape_runs)
    if args.report:
        write_report(args.report, load_json(destination))
    print(destination)
