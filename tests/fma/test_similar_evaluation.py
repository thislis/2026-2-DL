from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest


evaluation = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/fma_similar_evaluation.py"))


def test_median_ratios_use_positive_actuals_and_top_tie_break():
    result = evaluation["metrics"](
        np.array([4, 1, 3, 2]), np.array([10, 10, 0, 3]), np.array([20, 4, 5, 3])
    )
    assert result["all_ratio_n"] == 3
    assert result["all_median_pred_over_actual"] == 1
    assert result["top_median_pred_over_actual"] == pytest.approx(0.4)
    assert result["n_zero"] == 1
    assert result["mape_pct"] == pytest.approx(100 * (1 + .6) / 3)


def test_paired_mape_weights_by_positive_tracks_and_wape_by_plays():
    ref = pd.DataFrame({"artist_id": [1, 1, 2, 2], "listens": [10, 10, 80, 0]})
    errors = {
        "A": [[0, 0, 80, 0], [0, 0, 80, 0]], "B": [[0, 0, 0, 0], [0, 0, 0, 0]],
        "C": [[20, 20, 0, 0], [0, 0, 0, 0]], "D": [[10, 10, 0, 0], [10, 10, 0, 0]],
        "E": [[10, 10, 0, 50], [10, 10, 0, 50]],
    }
    result = evaluation["paired_metrics"](ref, errors)
    assert result["paired_wape"]["n_artists"] == 2
    wape = result["paired_wape"]["comparisons"]
    mape = result["paired_mape"]["comparisons"]
    assert wape["C-A"] == {"difference_pp": -60.0, "ci95_pp": [-100.0, 100.0]}
    assert mape["C-A"]["difference_pp"] == pytest.approx(100 / 3)
    assert mape["C-A"]["ci95_pp"] == [-100.0, 100.0]
    assert mape["C-E"] == {"difference_pp": 0.0, "ci95_pp": [0.0, 0.0]}
    assert wape["C-E"]["difference_pp"] == -50
