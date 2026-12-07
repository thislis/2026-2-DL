import numpy as np
import pytest

from music_popularity.fma.performance import count_metrics


def test_count_metrics_resolves_top_decile_ties_by_track_id():
    ids = np.arange(11)[::-1]
    actual = np.array([100, 100] + [0] * 9)
    predicted = np.array([100, 30, 30] + [0] * 8)
    result = count_metrics(ids, actual, predicted)
    assert result["top_k"] == 2
    assert result["top_recall"] == 0.5
    assert result["wape_pct"] == pytest.approx(50)
    assert result["top_mean_bias"] == -35
    assert count_metrics(ids[::-1], actual[::-1], predicted[::-1]) == result


def test_wape_undefined_for_all_zero_actuals():
    assert count_metrics([1], [0], [2])["wape_pct"] is None
