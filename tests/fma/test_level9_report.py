import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.level9_report import write_comparison


def _example():
    manifest = pd.DataFrame({"track_id": [10, 20, 30], "artist_id": pd.array([1, 2, None], dtype="Int64"),
                             "genre": ["Rock", "Rock", "Experimental"], "stanine_grade": [2, 8, 9],
                             "listens": [400., 4695., 9272.], "split": "test"})
    grades, listens, costs = [], [], []
    for number in range(1, 7):
        base = manifest.rename(columns={"stanine_grade": "actual_grade"}).assign(seed=42, condition=number)
        grades.append(base.assign(predicted_grade=[2, 6, 7 if number == 2 else 8]))
        logs = np.log1p(base.listens) - (2 if number == 2 else 1)
        listens.append(base.assign(predicted_log_listens=logs, predicted_listens=np.maximum(0, np.expm1(logs))))
        for task in ("stanine", "listens"):
            costs.append(dict(task=task, condition=number, seed=42, selected_epoch=2, stop_epoch=7,
                              optimizer_steps=70, elapsed_seconds=1.2345, stop_reason="patience"))
    return manifest, pd.concat(grades, ignore_index=True), pd.concat(listens, ignore_index=True), pd.DataFrame(costs)


def test_level9_report_uses_common_tracks_and_full_error_denominators(tmp_path):
    manifest, grade, listens, costs = _example()
    (tmp_path / "cohorts").mkdir()
    (tmp_path / "cohorts/summary.csv").write_text("stub", encoding="utf-8")
    path = write_comparison(grade, tmp_path, regression_predictions=listens.sample(frac=1, random_state=42),
                            run_costs=costs, test_manifest=manifest, dataset_name="synthetic <FMA>")
    html = path.read_text(encoding="utf-8")
    assert "synthetic &lt;FMA&gt;" in html and "cohorts/summary.csv" in html
    summary = pd.read_csv(tmp_path / "stanine-metrics.csv").set_index(["condition", "scope"])
    assert len(summary) == 30
    all_tracks = summary.loc[(1, "all")]
    assert all_tracks.grade_mae == 1 and all_tracks.genre_macro_mae == 1
    top = summary.loc[(2, "grade_9")]
    assert top.tracks == top.grade9_tracks == 1 and top.grade9_recall == 0
    assert top.absolute_error_sum == 2 and top.absolute_error_share == pytest.approx(.5)
    assert summary.loc[(2, "all"), "genre_macro_mae"] == 1.5
    assert summary.loc[(2, "all"), "grade_mae"] == pytest.approx(4 / 3)
    bands = pd.read_csv(tmp_path / "stanine-by-grade.csv")
    assert len(bands) == 6 * 9
    assert bands.loc[bands.condition.eq(2), "absolute_error_share"].sum() == pytest.approx(1)
    assert bands.loc[bands.actual_grade.eq(9), "mean_predicted"].tolist() == [8, 7, 8, 8, 8, 8]
    tails = pd.read_csv(tmp_path / "listens-high-counts.csv").set_index(["condition", "minimum_listens"])
    assert tails.loc[(1, 4695), "tracks"] == 2
    assert tails.loc[(1, 9272), "absolute_error_sum"] == pytest.approx(9272 - np.expm1(np.log1p(9272) - 1))
    pairs = pd.read_csv(tmp_path / "comparisons.csv").set_index(["task", "scope", "metric", "reference_condition", "changed_condition"])
    assert len(pairs) == 7 * 5 * 4
    assert pairs.loc[("stanine", "all", "genre_macro_mae", 1, 2), "difference"] == .5
    assert pairs.loc[("listens", "all", "rmse_log", 1, 2), "difference"] == pytest.approx(1)
    assert pairs.loc[("listens", "all", "rmse_log", 2, 4), "difference"] == pytest.approx(-1)
    read_costs = pd.read_csv(tmp_path / "training-costs.csv").set_index(["task", "condition"])
    assert read_costs.loc[("stanine", 6), "elapsed_seconds"] == 1.2345


@pytest.mark.parametrize("problem", ["missing_track_for_all", "changed_genre_one_task", "duplicate", "count_conversion"])
def test_level9_report_rejects_incomparable_or_invalid_predictions(tmp_path, problem):
    manifest, grade, listens, costs = _example()
    if problem == "missing_track_for_all":
        grade = grade.loc[grade.track_id.ne(20)]
        listens = listens.loc[listens.track_id.ne(20)]
    elif problem == "changed_genre_one_task":
        listens.loc[0, "genre"] = "Experimental"
    elif problem == "duplicate":
        grade = pd.concat([grade, grade.head(1)])
    else:
        listens.loc[0, "predicted_listens"] = 0
    with pytest.raises(ValueError):
        write_comparison(grade, tmp_path, regression_predictions=listens, run_costs=costs, test_manifest=manifest)
    assert not list(tmp_path.iterdir())


def test_level9_report_handles_empty_slices_and_unavailable_training_cohorts(tmp_path):
    manifest, grade, listens, costs = _example()
    manifest = manifest.iloc[:1]
    grade = grade.loc[grade.track_id.eq(10) & grade.condition.ne(6)]
    listens = listens.loc[listens.track_id.eq(10) & listens.condition.ne(6)]
    path = write_comparison(grade, tmp_path, regression_predictions=listens,
                            run_costs=costs[costs.condition.ne(6)], test_manifest=manifest)
    assert "평가에서 빠진 조건" in path.read_text(encoding="utf-8")
    slices = pd.read_csv(tmp_path / "stanine-metrics.csv").set_index(["condition", "scope"])
    assert slices.loc[(1, "experimental"), "tracks"] == 0
    assert pd.isna(slices.loc[(1, "experimental"), "grade_mae"])
    assert pd.isna(slices.loc[(1, "all"), "absolute_error_share"])
    pairs = pd.read_csv(tmp_path / "comparisons.csv")
    assert not pairs.changed_condition.eq(6).any()
