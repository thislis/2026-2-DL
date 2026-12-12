from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import fma_artist_moe_trees as trees


def test_lds_weights_preserve_genre_ratios_in_bin_and_upweight_rare_bin():
    counts = np.array([100] * 20 + [4000])
    genre = np.ones(len(counts))
    genre[0] = 1.5
    weights = trees.lds_weights(counts, genre, **trees.LDS)
    assert weights.mean() == pytest.approx(1.)
    assert weights[0] / weights[1] == pytest.approx(1.5)
    assert weights[-1] > weights[1] > 0


def test_features_keep_row_order_and_exclude_identifiers_targets_and_source():
    rows = pd.DataFrame(dict(track_id=[18, 3], source=["Medium", "Large"], genre=["Rock", "New"],
                             listens=[800, 900], rms=[0.2, 0.8]), index=[17, 2])
    encoded = trees.encode(rows, ["rms"], ["Rock"], np.zeros((2, 1)), np.array([[1], [0]]),
                           ["prior_track_count"])
    assert list(encoded) == ["rms", "genre_Rock", "prior_track_count", "observed_prior_track_count"]
    assert list(encoded.index) == [17, 2]
    assert encoded.genre_Rock.tolist() == [1, 0]
    assert encoded.observed_prior_track_count.tolist() == [1, 0]


@pytest.mark.parametrize("objective", trees.OBJECTIVES)
def test_count_units_and_objective_specific_target(monkeypatch, objective):
    train = pd.DataFrame(dict(listens=[0, 20, 50], train_weight=[1., .5, 1.5]))
    log_scale = objective in ("log_mse", "lds")
    valid = np.array([99, 0])
    values = np.array([np.log1p(123) if log_scale else 123, -0.1])

    class Regressor:
        def __init__(self, **options):
            assert options["objective"] == trees.OBJECTIVES[objective]
            assert options["metric"] == "None"
            if objective == "tweedie":
                assert options["tweedie_variance_power"] == 1.5

        def fit(self, inputs, y, sample_weight, eval_set, eval_metric, callbacks):
            np.testing.assert_allclose(y, np.log1p(train.listens) if log_scale else train.listens)
            assert sample_weight.mean() == pytest.approx(1.)
            if objective != "lds":
                np.testing.assert_allclose(sample_weight, train.train_weight)
            labels = eval_set[0][1]
            np.testing.assert_allclose(labels, np.log1p(valid) if log_scale else valid)
            name, score, higher = eval_metric(labels, values)
            assert name == "rmse_log" and not higher
            assert score == pytest.approx(np.log(124 / 100) / np.sqrt(2))
            callbacks[0](SimpleNamespace(iteration=0, end_iteration=1,
                                         evaluation_result_list=[("valid", name, score, higher)]))

        def predict(self, inputs, num_iteration):
            assert num_iteration == 1
            return values

    monkeypatch.setattr(trees.lgb, "LGBMRegressor", Regressor)
    prediction, details = trees.fit_predict(train, None, None, objective, 42, valid)
    np.testing.assert_allclose(prediction, [123, 0])
    assert details["best_iteration"] == 1 and not details["stopped_early"]


def test_patience_ignores_small_improvement_but_keeps_best_iteration():
    callback = trees.ValidationStop(patience=3, min_delta=0.001)
    with pytest.raises(trees.lgb.callback.EarlyStopException) as stopped:
        for index, score in enumerate([1.0, 0.990, 0.9897, 0.9895, 0.9901]):
            callback(SimpleNamespace(iteration=index, end_iteration=96,
                                     evaluation_result_list=[("valid", "rmse_log", score, False)]))
    assert callback.iterations == 5
    assert callback.best_iteration == 4
    assert stopped.value.best_iteration == 3
    assert callback.stopped_early


def test_history_subgroups_match_validation_order(tmp_path):
    path = tmp_path / "features.parquet"
    pd.DataFrame(dict(track_id=[2, 1], has_history=[1, 1], has_listens=[1, 0])).to_parquet(path)
    valid = pd.DataFrame(dict(track_id=[1, 2]))
    assert trees.observed(valid, None, path, "none").tolist() == [True, True]
    assert trees.observed(valid, None, path, "full").tolist() == [False, True]
