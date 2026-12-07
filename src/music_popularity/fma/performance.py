"""Count-scale accuracy and hit retrieval on the same set of unique tracks."""

import numpy as np


def count_metrics(track_ids, actual_counts, predicted_counts):
    """Return WAPE in percent, recall in [0, 1], and signed top-group bias in plays."""
    ids = np.asarray(track_ids)
    actual = np.asarray(actual_counts, dtype=np.float64)
    predicted = np.asarray(predicted_counts, dtype=np.float64)
    if ids.ndim != 1 or not ids.size or actual.shape != ids.shape or predicted.shape != ids.shape:
        raise ValueError("Expected equally sized, nonempty vectors of tracks and counts")
    if np.unique(ids).size != ids.size:
        raise ValueError("A track can appear only once per evaluation")
    if not (np.isfinite(actual).all() and np.isfinite(predicted).all()):
        raise ValueError("Counts must be finite")
    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Counts must be nonnegative")

    # Use the same tie break for baselines with constant predictions and for observations.
    k = (ids.size + 9) // 10
    hits = np.lexsort((ids, -actual))[:k]
    candidates = np.lexsort((ids, -predicted))[:k]
    error = predicted - actual
    absolute = np.abs(error)
    actual_sum = actual.sum()
    return {
        "n_tracks": int(ids.size),
        "mae_count": float(absolute.mean()),
        "wape_pct": float(100 * absolute.sum() / actual_sum) if actual_sum > 0 else None,
        "rmse_log": float(np.sqrt(np.mean((np.log1p(predicted) - np.log1p(actual)) ** 2))),
        "top_k": int(k),
        "top_recall": float(np.intersect1d(hits, candidates).size / k),
        "top_actual_mean": float(actual[hits].mean()),
        "top_predicted_mean": float(predicted[hits].mean()),
        "top_mean_bias": float(error[hits].mean()),
    }
