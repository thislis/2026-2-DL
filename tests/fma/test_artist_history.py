import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.artist_history import history_features


def test_asof_history_excludes_future_self_same_day_and_missing_release():
    catalog = pd.DataFrame({
        "track_id": [1, 2, 3, 4, 5, 6], "artist_id": [7, 7, 7, 7, 7, 8],
        "track_date_created": ["2015-01-01", "2015-01-05 08:30", "2015-01-03",
                               "2014-12-01", "2015-01-05 19:00", "2015-02-02"],
        "album_date_released": ["2015-01-02", "2015-01-07", "2015-01-08",
                                None, "2015-01-05", "2015-02-02"],
    })
    snapshots = pd.DataFrame({
        "artist_id": [7, 7, 7, 8], "observed_at": [
            "2015-01-04T08:00Z", "2015-01-04T19:00Z", "2015-01-05", "2015-01-04"
        ], "prior_listens": [10, 12, 99, 0],
    })
    data = history_features([5, 2, 4, 1, 6], catalog, snapshots)
    np.testing.assert_equal(data.prior_tracks.to_numpy(), [1, 1, np.nan, 0, 0])
    np.testing.assert_equal(data.prior_listens.to_numpy(), [12, 12, np.nan, np.nan, 0])
    with pytest.raises(ValueError, match="Invalid artist"):
        history_features([1], catalog, pd.concat([snapshots, snapshots.iloc[:1]]))
