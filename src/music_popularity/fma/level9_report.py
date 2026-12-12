"""Compare six training cohorts on paired predictions from the fixed FMA test split."""

from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from .evaluation import _artist_groups
from .imbalance_report import GRADES, _grade_metrics, _listens_metrics, _number, _table
from .level9_charts import REPORT_STYLE, render_charts
from .level9_data import CONDITIONS


TASK_NAMES = {"stanine": "인기 등급", "listens": "누적 재생 수"}
COHORT_NAMES = {"baseline": "기준선", "exclude-grade9": "9등급 제외",
                "match-mean-median": "평균·중앙값 조정"}
SLICES = {"all": "전체", "grades_1_8": "1~8등급", "grade_9": "9등급",
          "experimental": "Experimental", "other_genres": "Experimental 외"}
ERROR_METRICS = {"stanine": ("genre_macro_mae", "grade_mae"), "listens": ("rmse_log", "mae_listens")}
IDENTITY = ["track_id", "artist_id", "genre", "listens", "actual_grade"]
COST_COLUMNS = ["task", "condition", "seed", "selected_epoch", "stop_epoch", "optimizer_steps",
                "elapsed_seconds", "stop_reason"]


def _condition_name(number):
    treatment, include = CONDITIONS[number]
    return f"{number}. {COHORT_NAMES[treatment]} · {'사용' if include else '미사용'}"


def _validate_runs(costs):
    costs = costs[COST_COLUMNS].copy()
    if costs.empty or costs.isna().any().any() or costs.duplicated(["task", "condition"]).any():
        raise ValueError("A complete training-cost record is required for each fitted model")
    conditions = set(costs.condition)
    expected = {(task, condition) for task in TASK_NAMES for condition in conditions}
    if (not conditions.issubset(CONDITIONS) or costs.seed.nunique() != 1
            or set(zip(costs.task, costs.condition)) != expected):
        raise ValueError("Both tasks must use the same available conditions and seed")
    if (not np.isfinite(costs[["selected_epoch", "stop_epoch", "optimizer_steps", "elapsed_seconds"]]).all().all()
            or costs.selected_epoch.lt(1).any() or costs.stop_epoch.lt(costs.selected_epoch).any()
            or costs.optimizer_steps.le(0).any() or costs.elapsed_seconds.lt(0).any()):
        raise ValueError("Invalid epochs, optimizer steps or elapsed time in training costs")
    return costs.sort_values(["condition", "task"])


def _test_frames(predictions, reference, conditions, seed, task):
    predicted = "predicted_grade" if task == "stanine" else "predicted_listens"
    columns = [*IDENTITY, "condition", "seed", predicted]
    if task == "listens":
        columns.append("predicted_log_listens")
    test = predictions.loc[predictions.split.eq("test"), columns].copy()
    if set(test.condition) != conditions or set(test.seed) != {seed}:
        raise ValueError(f"{task} predictions must cover the fitted conditions and seed")
    if test.drop(columns="artist_id").isna().any().any() or test.duplicated(["condition", "track_id"]).any():
        raise ValueError(f"{task} test prediction has missing fields or duplicate track IDs")
    if task == "stanine" and not test.predicted_grade.isin(GRADES).all():
        raise ValueError("Predicted grades must be integers from 1 to 9")
    if task == "listens":
        if not np.isfinite(test[["predicted_log_listens", predicted]]).all().all():
            raise ValueError("Predicted listens and log listens must be finite")
        with np.errstate(over="ignore"):
            converted = np.maximum(0, np.expm1(test.predicted_log_listens.to_numpy(dtype=np.float64)))
        if not np.allclose(test[predicted], converted, rtol=1e-10, atol=1e-10):
            raise ValueError("Predicted listens disagree with the inverse-transformed log output")
    actual = "actual_grade" if task == "stanine" else "listens"
    test["absolute_error"] = (test[predicted].astype(float) - test[actual].astype(float)).abs()
    test["known_artist"] = pd.Series(_artist_groups(test), index=test.index)
    test["known_artist"] = test.known_artist.mask(test.known_artist.str.startswith("unknown_track_"))
    for condition, group in test.groupby("condition", sort=True, observed=True):
        identity = group[IDENTITY].set_index("track_id").sort_index()
        try:
            pd.testing.assert_frame_equal(identity, reference, check_dtype=False, check_exact=True,
                                          check_categorical=False, check_index_type=False)
        except AssertionError as exc:
            raise ValueError(f"{task} condition {condition} disagrees with the fixed test tracks or labels") from exc
        yield condition, group


def _summary(frame, task, total_error):
    count = len(frame)
    absolute_error = float(frame.absolute_error.sum())
    result = {"tracks": count, "genres": frame.genre.nunique(), "absolute_error_sum": absolute_error,
              "absolute_error_share": absolute_error / total_error if total_error else np.nan}
    if task == "stanine":
        metrics = _grade_metrics(frame) if count else {}
        result.update(grade_mae=metrics.get("grade_mae"), grade9_tracks=metrics.get("grade9_tracks", 0),
                      grade9_recall=metrics.get("grade9_recall"), mean_actual=frame.actual_grade.mean(),
                      mean_predicted=frame.predicted_grade.mean(),
                      genre_macro_mae=frame.groupby("genre", observed=True).absolute_error.mean().mean())
    else:
        metrics = _listens_metrics(frame) if count else {}
        result.update(mean_actual=frame.listens.mean(), mean_predicted=frame.predicted_listens.mean(),
                      rmse_log=metrics.get("rmse_log"), mae_listens=metrics.get("mae_listens"),
                      bias_listens=metrics.get("bias_listens"))
    return result


def _measure(predictions, reference, conditions, seed, task):
    slices, grades, tails = [], [], []
    for condition, frame in _test_frames(predictions, reference, conditions, seed, task):
        keys = {"seed": seed, "condition": condition}
        total = float(frame.absolute_error.sum())
        experimental = frame.genre.eq("Experimental")
        scopes = {"all": frame, "grades_1_8": frame[frame.actual_grade.lt(9)], "grade_9": frame[frame.actual_grade.eq(9)],
                  "experimental": frame[experimental], "other_genres": frame[~experimental]}
        slice_rows = [{**keys, "scope": scope, **_summary(group, task, total)} for scope, group in scopes.items()]
        grade_rows = [{**keys, "actual_grade": grade, **_summary(frame[frame.actual_grade.eq(grade)], task, total)}
                      for grade in GRADES]
        for parts in (grade_rows, slice_rows[1:3], slice_rows[3:5]):
            if sum(row["tracks"] for row in parts) != len(frame) or not np.isclose(
                sum(row["absolute_error_sum"] for row in parts), total, rtol=1e-12, atol=1e-9
            ):
                raise ValueError(f"{task} condition {condition} does not partition the test tracks and errors")
        slices.extend(slice_rows)
        grades.extend(grade_rows)
        if task == "listens":
            for minimum in (4695, 9272):
                tails.append({**keys, "minimum_listens": minimum,
                              **_summary(frame[frame.listens.ge(minimum)], task, total)})
    return pd.DataFrame(slices), pd.DataFrame(grades), pd.DataFrame(tails)


def _comparisons(measurements, conditions, seed):
    rows = []
    # Each ordered pair is evaluated on exactly the same tracks within a scope.
    pairs = [(1, 2), (3, 4), (5, 6), (1, 3), (2, 4), (1, 5), (2, 6)]
    for task, metrics in measurements.items():
        indexed = metrics.set_index(["condition", "scope"])
        for reference, changed in pairs:
            if reference not in conditions or changed not in conditions:
                continue
            for scope in SLICES:
                for metric in ERROR_METRICS[task]:
                    base = indexed.at[(reference, scope), metric]
                    observed = indexed.at[(changed, scope), metric]
                    rows.append({"seed": seed, "task": task, "scope": scope, "metric": metric,
                                 "reference_condition": reference, "changed_condition": changed,
                                 "reference_error": base, "changed_error": observed, "difference": observed - base})
    return pd.DataFrame(rows, columns=["seed", "task", "scope", "metric", "reference_condition",
                                      "changed_condition", "reference_error", "changed_error", "difference"])


LABELS = {"condition": "조건 · Experimental", "scope": "테스트 범위", "tracks": "곡 수", "genres": "장르 수",
          "genre_macro_mae": "장르 평균 MAE", "grade_mae": "등급 MAE", "grade9_tracks": "실제 9등급 곡 수",
          "grade9_recall": "9등급 재현율", "rmse_log": "RMSE-log", "mae_listens": "MAE (회)",
          "bias_listens": "평균 부호 오차 (회)", "mean_actual": "실제 평균", "mean_predicted": "예측 평균",
          "absolute_error_sum": "절대오차 합", "absolute_error_share": "전체 절대오차 비중",
          "minimum_listens": "실제 재생 수 하한", "actual_grade": "실제 등급", "task": "과제", "metric": "지표",
          "reference_condition": "기준 조건", "changed_condition": "비교 조건", "reference_error": "기준 오차",
          "changed_error": "비교 오차", "difference": "오차 차이", "selected_epoch": "선택 epoch",
          "stop_epoch": "종료 epoch", "optimizer_steps": "총 업데이트", "elapsed_seconds": "학습 시간 (초)",
          "stop_reason": "종료 사유"}


def _html_table(frame, columns):
    display = frame.loc[:, columns].copy()
    for column in columns:
        if column in {"condition", "reference_condition", "changed_condition"}:
            display[column] = display[column].map(_condition_name)
        elif column in ("scope", "task", "metric"):
            display[column] = display[column].map({"scope": SLICES, "task": TASK_NAMES, "metric": LABELS}[column])
        elif column in ("grade9_recall", "absolute_error_share"):
            display[column] = display[column].map(lambda value: _number(value, ".2%"))
        elif pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: _number(value, ",.3f"))
    return _table([LABELS[c] for c in columns], display.itertuples(index=False, name=None))


def write_comparison(predictions, output, *, regression_predictions, run_costs, test_manifest,
                     dataset_name="fma-medium-large-resplit-v2"):
    """Validate the paired test set, then publish the six-condition HTML and CSV report."""
    reference = test_manifest.rename(columns={"stanine_grade": "actual_grade"})[IDENTITY].set_index("track_id").sort_index()
    if (reference.empty or reference.index.hasnans or not reference.index.is_unique
            or reference.genre.isna().any() or not reference.actual_grade.isin(GRADES).all()
            or not np.isfinite(reference.listens).all() or reference.listens.lt(0).any()
            or ("split" in test_manifest and not test_manifest.split.eq("test").all())):
        raise ValueError("The reference must contain the unique, complete test tracks and targets")
    costs = _validate_runs(run_costs)
    seed = int(costs.seed.iloc[0])
    conditions = set(costs.condition)
    output = Path(output)
    tables = {"training-costs": costs}
    metrics = {}
    sections = []
    for task, frame in [("stanine", predictions), ("listens", regression_predictions)]:
        slices, grades, tails = _measure(frame, reference, conditions, seed, task)
        metrics[task] = slices
        tables[f"{task}-metrics"] = slices
        tables[f"{task}-by-grade"] = grades
        slice_columns = ["condition", "scope", "tracks", "genres", *ERROR_METRICS[task]]
        slice_columns += ["grade9_tracks", "grade9_recall"] if task == "stanine" else ["bias_listens"]
        slice_columns += ["absolute_error_sum", "absolute_error_share"]
        sections.extend([f"<h2>{TASK_NAMES[task]}</h2>", "<h3>전체 테스트</h3>",
                         _html_table(slices[slices.scope.eq("all")], slice_columns),
                         "<details><summary>인기 등급·장르별 공통 평가 집합</summary>",
                         _html_table(slices[slices.scope.ne("all")], slice_columns), "</details>"])
        grade_cols = ["condition", "actual_grade", "tracks", "mean_actual", "mean_predicted", ERROR_METRICS[task][1],
                      "absolute_error_sum", "absolute_error_share"]
        sections.extend(["<details><summary>실제 등급별 예측과 절대오차</summary>",
                         _html_table(grades, grade_cols), "</details>"])
        if task == "listens":
            tables["listens-high-counts"] = tails
            sections.extend(["<details><summary>4,695회 이상·9,272회 이상 재생된 곡</summary>",
                             _html_table(tails, ["condition", "minimum_listens", "tracks", "mean_actual",
                                                 "mean_predicted", "bias_listens", "absolute_error_share"]), "</details>"])
    pairs = _comparisons(metrics, conditions, seed)
    tables["comparisons"] = pairs
    contrast_cols = ["task", "scope", "reference_condition", "changed_condition", "metric",
                     "reference_error", "changed_error", "difference"]
    sections.extend(["<h2>같은 테스트곡에서의 조건별 차이</h2>",
                     "<p>차이는 비교 조건 오차에서 기준 조건 오차를 뺀 값이다. 장르 사용 여부의 차이는 "
                     "Experimental 미사용 오차에서 사용 오차를 뺀 값으로, 양수이면 미사용 시 오차가 커졌다.</p>",
                     _html_table(pairs[pairs.scope.eq("all")], contrast_cols),
                     "<details><summary>평가 집합별 조건 차이</summary>",
                     _html_table(pairs[pairs.scope.ne("all")], contrast_cols), "</details>", "<h2>학습 비용</h2>",
                     _html_table(costs, ["task", "condition", "selected_epoch", "stop_epoch", "optimizer_steps",
                                         "elapsed_seconds", "stop_reason"])])
    unavailable = sorted(set(CONDITIONS) - conditions)
    omitted = " · ".join(_condition_name(c) for c in unavailable)
    html = [
        '<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" '
        'content="width=device-width,initial-scale=1"><title>FMA 인기 예측 조건 비교</title>',
        f"<style>{REPORT_STYLE}</style></head><body><main><header>",
        "<h1>9등급 제외·재생 수 분포 조정·Experimental 학습곡 비교</h1>",
        f"<p>데이터셋 {escape(str(dataset_name))}, 시드 {seed}, 고정 테스트 {len(reference):,}곡. 입력은 "
        "30초 음원의 128밴드 log-Mel, T148 음향 통계, 대표 장르다. 원래 검증 분할로 epoch를 선택했다. "
        "오차 비중은 각 모델의 전체 테스트 절대오차 합을 분모로 한다.</p>",
    ]
    if omitted:
        html.append(f"<p>학습 목록을 구성할 수 없어 평가에서 빠진 조건은 {escape(omitted)}이다.</p>")
    if (output / "cohorts/summary.csv").is_file():
        html.append('<p><a href="cohorts/summary.csv">조건별 학습곡 수와 재생 수 분포</a></p>')
    html.append("</header>")
    html.append(render_charts(tables, TASK_NAMES, SLICES, ERROR_METRICS, LABELS, {
        number: {"treatment": COHORT_NAMES[treatment], "experimental": include}
        for number, (treatment, include) in CONDITIONS.items() if number in conditions
    }))
    html.append('<details id="result-tables"><summary>전체 결과표</summary>')
    html.extend(sections)
    html.extend(["</details>", "<h2>결과 CSV</h2>",
                 " · ".join(f'<a href="{name}.csv">{name}.csv</a>' for name in tables),
                 "</main></body></html>"])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for name, data in tables.items():
            data.to_csv(staging / f"{name}.csv", index=False)
        (staging / "comparison.html").write_text("\n".join(html) + "\n", encoding="utf-8")
        for name in [*(f"{name}.csv" for name in tables), "comparison.html"]:
            (staging / name).replace(output / name)
    return output / "comparison.html"
