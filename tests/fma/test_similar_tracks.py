import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.similar_tracks import SimilarTrackIndex


def test_train_only_neighbors_exclude_self_artist_and_fallback_only_when_needed():
    # Held-out labels deliberately cannot be used as play counts.
    manifest = pd.DataFrame({
        "track_id": [9, 1, 4, 5, 2, 8, 10],
        "artist_id": [2, 2, 3, None, 5, 6, 9],
        "split": ["training"] * 5 + ["validation", "test"],
        "listens": [21, 11, 14, 15, 12, np.nan, np.nan],
    })
    features = np.array([[0], [0], [1], [0], [-1], [0], [0]])
    index = SimilarTrackIndex(manifest, features, [1, 1, 1, 1, 2, 1, 1])
    rows = index.query([[0], [0], [0], [0]], genre_ids=[1, 2, 0, 1],
                       artist_ids=[2, 5, None, None], track_ids=[9, 2, 8, 1])
    assert rows.neighbor_ids.tolist() == [[4], [1, 9, 4], [1, 9, 2, 4], [4]]
    assert rows.fallback.tolist() == [False, True, True, False]
    assert rows.loc[0, "trimmed_mean"] == 14


def test_tie_at_cutoff_and_raw_play_count_statistics():
    ids = np.arange(52, 0, -1)
    # Track 50 is selected by the ID tie break even though its play count is extreme.
    manifest = pd.DataFrame({"track_id": ids, "artist_id": ids, "split": "training",
                             "listens": np.where(ids == 50, 100_000, ids)})
    index = SimilarTrackIndex(manifest, np.zeros((len(ids), 1)), np.ones(len(ids)))
    row = index.query([0], [1]).iloc[0]
    assert row.neighbor_ids == list(range(1, 51))
    assert row.n_neighbors == 50 and not row.fallback
    assert row.trimmed_mean == np.mean(np.arange(6, 46))
    assert row.p90 == pytest.approx(45.1)


def test_no_eligible_reference_fails_explicitly():
    manifest = pd.DataFrame({"track_id": [3], "artist_id": [2], "split": ["training"], "listens": [80]})
    index = SimilarTrackIndex(manifest, [[1]], [1])
    with pytest.raises(ValueError, match="No eligible training reference"):
        index.query([1], [1], artist_ids=[2])
