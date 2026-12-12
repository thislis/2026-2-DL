"""In-memory checks for source schedules, validation metrics and as-of history inputs."""
import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.artist_moe_data import (evaluate_predictions, fit_history,
                                                 prediction_frame, transform_history)
from music_popularity.fma.artist_moe_training import EarlyStopping, stages, batches


def test_patience_delta_does_not_hide_true_minimum():
    stop = EarlyStopping(patience=7, min_delta=.001)
    assert stop.update(1.) == (True, False)
    assert stop.update(.9995) == (True, False)
    assert stop.best == .9995 and stop.reference == 1. and stop.waited == 1
    assert stop.update(.997) == (True, False)
    assert stop.waited == 0
    for _ in range(6):
        assert stop.update(.997) == (False, False)
    assert stop.update(.9968) == (True, True)
    assert stop.best == .9968
    with pytest.raises(ValueError):
        stop.update(float("nan"))


def test_fixed_budget_and_sampling():
    assert stages("D2", 50, .30) == [("Large", 15), ("Medium", 35)]
    assert stages("D1", 50, .30) == [("Medium", 50)]
    a = list(batches([2, 4, 5], 19, 8, np.random.default_rng(42)))
    assert a == list(batches([2, 4, 5], 19, 8, np.random.default_rng(42)))
    assert [len(chunk) for chunk in a] == [8, 8, 3]
    assert set(sum(a, [])) <= {2, 4, 5}


def test_track_join_uses_only_training_stats():
    source = pd.DataFrame(dict(track_id=[4, 2, 3, 1], prior_track_count=[0, 3, 9999, 1],
                               has_history=[0, 1, 1, 1])).set_index("track_id")
    train = pd.DataFrame({"track_id": [1, 2]})
    stats = fit_history(train, source, "counts")
    assert stats["center"] == pytest.approx([np.log([2, 4]).mean()])
    val, mask = transform_history(pd.DataFrame({"track_id": [4, 3]}), source, stats)
    assert mask[:, 0].tolist() == [0., 1.] and val[0, 0] == 0. and val[1, 0] > 1.


def test_group_errors_and_gate_counts():
    frame = pd.DataFrame(dict(track_id=[1, 2, 3], split="validation",
                              source=["Medium", "Medium", "Large"], genre="Rock",
                              stanine_grade=[1, 5, 7], listens=[100, 1100, 3000]))
    result = prediction_frame(frame, [100, 1300, 2700], "D1", 42, gate_probs=np.eye(3))
    metrics = evaluate_predictions(result).set_index(["source", "group"])
    assert metrics.loc[("Medium", "all"), "mae"] == 100
    assert metrics.loc[("all", "high"), "bias"] == -300
    assert metrics.loc[("all", "high"), "predicted_high"] == 1
    assert metrics.loc[("all", "all"), "high_recall"] == 1
    with pytest.raises(ValueError, match="probability"):
        prediction_frame(frame, [1., 2., 3.], "D1", 42, gate_probs=np.ones((3, 3)))
