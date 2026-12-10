import re

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.imbalance_report import write_comparison


@pytest.fixture
def predictions():
    grades = [1, 1, 1, 9]
    genres = ["Rock", "Rock", "Rock", "Novelty <Live>"]
    artists = [1, 1, None, 5]
    errors = [2, 1, 0, 4, 0, 3, 2, 1]
    rows = []
    for split, offset in (("validation", 100), ("test", 200)):
        for condition, error in enumerate(errors, start=1):
            for index, grade in enumerate(grades):
                predicted = grade + error if genres[index] == "Rock" else grade
                rows.append({"seed": 42, "split": split, "condition": condition, "track_id": offset + index,
                             "genre": genres[index], "artist_id": artists[index], "actual_grade": grade,
                             "predicted_grade": predicted})
    return pd.DataFrame(rows).astype({"actual_grade": "uint8", "predicted_grade": "uint8"})


@pytest.fixture
def regression_predictions(predictions):
    predictions["listens"] = np.where(predictions.actual_grade.eq(9), 15, 0)
    frame = predictions.drop(columns="predicted_grade").copy()
    errors = frame.condition.map({1: 2, 2: 1, 3: 0, 4: 4, 5: 0, 6: 3, 7: 2, 8: 1})
    errors = errors.where(frame.split.eq("test"), errors / 2)
    frame["predicted_log_listens"] = np.log1p(frame.listens) - errors
    frame["predicted_listens"] = np.maximum(0, np.expm1(frame.predicted_log_listens))
    return frame


def test_reports_full_split_metrics_genre_coverage_and_effects(tmp_path, predictions):
    report = write_comparison(predictions, tmp_path, dataset_name="synthetic <fixture>")
    html = report.read_text(encoding="utf-8")
    assert 'lang="ko"' in html
    assert "synthetic &lt;fixture&gt;" in html
    assert "Novelty &lt;Live&gt;" in html
    assert "전체 테스트의 방법별 효과" in html
    assert "이상치 제거율" not in html

    metrics = pd.read_csv(tmp_path / "metrics.csv").set_index(["condition", "split"])
    assert len(metrics) == 8 * 2
    assert set(metrics.tracks) == {4}
    assert "scope" not in metrics
    assert "outlier_removed_tracks" not in metrics
    baseline = metrics.loc[(1, "test")]
    assert baseline.genre_macro_mae == 1.0
    assert baseline.grade_mae == 1.5
    assert baseline.macro_f1 == pytest.approx(1 / 9)
    assert baseline.grade9_tracks == baseline.grade9_recall == 1
    assert baseline.artists == 2
    assert baseline.unknown_artist_tracks == 1
    assert baseline.genres == 2

    genres = pd.read_csv(tmp_path / "metrics-by-genre.csv").set_index(["condition", "split", "genre"])
    rock = genres.loc[(1, "test", "Rock")]
    assert pd.isna(rock.grade9_recall)
    assert rock.track_fraction == .75
    assert rock.tracks == 3
    assert rock.artists == 1

    effects = pd.read_csv(tmp_path / "factorial-effects.csv").set_index("method")
    assert effects.mae_improvement.to_dict() == {"outliers": .375, "sampling": .875, "cap": -.875}
    pairs = pd.read_csv(tmp_path / "factorial-pairs.csv")
    assert len(pairs) == 12
    sampling = pairs[pairs.method.eq("sampling")]
    assert list(zip(sampling.off_condition, sampling.on_condition, sampling.mae_improvement)) == [
        (1, 3, 1), (2, 5, .5), (4, 7, 1), (6, 8, 1),
    ]


def test_repeated_seeds_preserve_paired_differences(tmp_path, predictions):
    replicate = predictions.assign(seed=2026)
    mask = replicate.split.eq("test") & replicate.condition.eq(3) & replicate.track_id.eq(203)
    replicate.loc[mask, "predicted_grade"] = 7
    report = write_comparison(pd.concat([replicate, predictions]), tmp_path)

    effects = pd.read_csv(tmp_path / "factorial-effects.csv")
    sampling = effects.loc[effects.method.eq("sampling")].set_index("seed").mae_improvement
    assert sampling.to_dict() == {42: .875, 2026: .625}
    assert "시드 평균" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize("column, changed", [("track_id", 999), ("actual_grade", 2)])
def test_reports_require_the_same_full_evaluation_for_every_condition(tmp_path, predictions, column, changed):
    mask = predictions.condition.eq(2) & predictions.track_id.eq(203)
    predictions.loc[mask, column] = changed
    with pytest.raises(ValueError, match="different test track IDs or metadata"):
        write_comparison(predictions, tmp_path)
    assert not list(tmp_path.iterdir())


def test_reports_require_the_same_full_evaluation_across_seeds(tmp_path, predictions):
    replicate = predictions.assign(seed=2026)
    replicate.loc[replicate.track_id.eq(103), "track_id"] = 999
    with pytest.raises(ValueError, match="seed 2026 has different validation track IDs or metadata"):
        write_comparison(pd.concat([predictions, replicate]), tmp_path)


def test_combined_report_preserves_grade_csvs_and_reports_listens(tmp_path, predictions, regression_predictions):
    ordinal = tmp_path / "ordinal"
    write_comparison(predictions, ordinal)
    output = tmp_path / "combined"
    regression_predictions = regression_predictions.astype({
        "track_id": "Int32", "artist_id": "Int64", "genre": "category", "actual_grade": "int64", "listens": "float64",
    }).sample(frac=1, random_state=7)
    report = write_comparison(predictions, output, regression_predictions=regression_predictions)
    html = report.read_text(encoding="utf-8")
    assert 'id="stanine"' in html and 'id="listens"' in html
    assert "RMSE-log (log1p)" in html and "MAE (회)" in html and "평균 편향 (회)" in html
    assert html.count("산정 불가") > 2
    links = re.findall(r'href="([^"#]+\.csv)"', html)
    assert len(links) == 8
    assert all((output / link).is_file() for link in links)
    for csv in ordinal.glob("*.csv"):
        assert csv.read_bytes() == (output / csv.name).read_bytes()

    metrics = pd.read_csv(output / "listens-metrics.csv").set_index(["condition", "split"])
    assert len(metrics) == 8 * 2
    baseline = metrics.loc[(1, "test")]
    count_error = 15 - np.expm1(np.log1p(15) - 2)
    assert baseline.rmse_log == 2
    assert metrics.loc[(1, "validation"), "rmse_log"] == 1
    assert baseline.mae_listens == pytest.approx(count_error / 4)
    assert baseline.wape == pytest.approx(count_error / 15)
    assert baseline.bias_listens == pytest.approx(-count_error / 4)
    assert baseline.tracks == 4
    assert baseline.artists == 2

    genres = pd.read_csv(output / "listens-metrics-by-genre.csv").set_index(["condition", "split", "genre"])
    rock = genres.loc[(1, "test", "Rock")]
    assert rock.rmse_log == 2 and rock.mae_listens == 0 and pd.isna(rock.wape)
    assert rock.track_fraction == .75 and rock.unknown_artist_tracks == 1
    assert f"{baseline.wape:.2%}" in html

    effects = pd.read_csv(output / "listens-factorial-effects.csv").set_index("method")
    assert effects.rmse_log_improvement.to_dict() == {"outliers": .75, "sampling": 1.75, "cap": -1.75}
    pairs = pd.read_csv(output / "listens-factorial-pairs.csv")
    assert len(pairs) == 12
    sampling = pairs[pairs.method.eq("sampling")]
    assert list(zip(sampling.off_rmse_log, sampling.on_rmse_log, sampling.rmse_log_improvement)) == [
        (2, 0, 2), (1, 0, 1), (4, 2, 2), (3, 1, 2),
    ]


@pytest.mark.parametrize("mismatch", ["seed", "condition", "track_id", "actual_grade", "listens", "partial_listens"])
def test_combined_report_requires_matched_evaluation(tmp_path, predictions, regression_predictions, mismatch):
    if mismatch == "seed":
        regression_predictions["seed"] = 47
        message = "same seeds"
    elif mismatch == "condition":
        regression_predictions = regression_predictions.loc[regression_predictions.condition.ne(8)]
        message = "All eight conditions"
    else:
        mask = regression_predictions.track_id.eq(203)
        column = mismatch
        if mismatch == "partial_listens":
            mask &= regression_predictions.condition.eq(2)
            column = "listens"
        regression_predictions.loc[mask, column] = 7
        message = "different test track IDs or metadata"
    with pytest.raises(ValueError, match=message):
        write_comparison(predictions, tmp_path, regression_predictions=regression_predictions)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("column, value, message", [
    ("listens", -1, "nonnegative"),
    ("predicted_listens", -1, "nonnegative"),
    ("predicted_log_listens", np.inf, "finite"),
    ("predicted_listens", np.inf, "finite"),
    ("predicted_log_listens", 1e300, "finite metrics"),
])
def test_combined_report_rejects_invalid_listens(tmp_path, predictions, regression_predictions, column, value, message):
    regression_predictions.loc[0, column] = value
    with pytest.raises(ValueError, match=message):
        write_comparison(predictions, tmp_path, regression_predictions=regression_predictions)
    assert not list(tmp_path.iterdir())
