import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.artist_moe_history import (
    LISTEN_FEATURES, MATCH_COLUMNS, attach_listens, catalog_history, match_report,
    pilot_sample, reviewed_matches,
)


def example():
    data = pd.DataFrame([
        (10, 1, "Single", 1, "2014-01-02", "2014-01-01"),
        (11, 1, "Single!", 2, "2014-02-01", "2014-02-01"),
        (12, 1, "Other", 1, "2014-01-02", "2014-01-01"),
        (13, 1, "New", 4, "2014-04-01", "2014-05-01"),
        (14, 1, "Same day", 5, "2015-01-01", "2014-10-01"),
        (15, 1, "New", 6, "2015-01-02", "2015-01-01"),
        (16, 1, "No date", 7, "2015-01-02", None),
        (17, 2, "First", 8, "2015-01-02", "2015-01-01"),
    ], columns=["track_id", "artist_id", "track_title", "album_id",
                "track_date_created", "album_date_released"])
    manifest = data.loc[data.track_id.isin([15, 16, 17]), ["track_id", "artist_id"]].copy()
    manifest["split"] = ["training", "training", "validation"]
    manifest["source"] = ["Medium", "Large", "Medium"]
    matches = pd.DataFrame([
        (10, 1, "artist", "a", "matched", "checked artist and recording"),
        (12, 1, "artist", "b", "matched", "checked artist and recording"),
        (15, 1, "artist", "c", "matched", "checked artist and recording"),
    ], columns=MATCH_COLUMNS)
    return data, manifest, matches


def test_catalog_cutoff_same_day_duplicates_and_unknowns():
    catalog, manifest, _ = example()
    result, pairs = catalog_history(manifest, catalog)
    assert pairs.prior_track_id.tolist() == [10, 12]
    assert result.prior_track_count.iloc[0] == 2
    assert result.prior_album_count.iloc[0] == 1
    assert result.career_length.iloc[0] == 364
    assert pd.isna(result.prior_track_count.iloc[1])
    assert result.prior_track_count.iloc[2] == 0
    assert result[LISTEN_FEATURES].isna().all().all()
    assert result.has_history.tolist() == [1, 0, 0]
    manifest.loc[manifest.track_id.eq(15), "split"] = "validation"
    with pytest.raises(ValueError, match="crosses"):
        catalog_history(manifest, catalog)


def test_pilot_is_training_only_and_reproducible_without_any_external_data():
    catalog, manifest, _ = example()
    targets, pairs = catalog_history(manifest, catalog)
    artists = pilot_sample(targets, size=1)
    assert artists.artist_id.tolist() == [1]
    assert artists.source_group.tolist() == ["Large+Medium"]
    report = match_report(artists, targets, pairs)
    assert report.status.eq("unavailable").all()
    assert report.numerator.isna().all()
    sample = pd.DataFrame({"track_id": range(600), "artist_id": range(600),
                           "split": ["training"] * 599 + ["test"],
                           "source": ["Medium"] * 400 + ["Large"] * 200,
                           "has_history": [0, 1] * 300})
    fixed = pilot_sample(sample)
    assert len(fixed) == fixed.artist_id.nunique() == 100
    assert 599 not in set(fixed.artist_id)
    assert fixed.groupby(["source_group", "has_history"]).size().to_dict() == {
        ("Medium", 0): 33, ("Medium", 1): 33, ("Large", 0): 17, ("Large", 1): 17
    }
    pd.testing.assert_frame_equal(fixed, pilot_sample(sample.sample(frac=1, random_state=13)))


def test_two_times_windows_and_true_zero_listens():
    catalog, manifest, matches = example()
    targets, pairs = catalog_history(manifest, catalog)
    reviews = reviewed_matches(matches, catalog)
    coverage = pd.DataFrame({"recording_key": ["a", "b"], "start_at": ["2013-12-10"] * 2,
                             "end_at": ["2015-01-01"] * 2})
    events = pd.DataFrame([
        ("a", "2014-12-30", "2014-12-31", "x"),
        ("a", "2014-12-31", "2015-01-01", "y"),  # registered too late
        ("a", "2015-01-01", "2015-01-01", "z"),  # cutoff day
        ("a", "2014-08-22", "2014-08-23", "w"),
        ("c", "2014-12-01", "2014-12-02", "q"),  # target song
    ], columns=["recording_key", "listened_at", "available_at", "listener_key"])
    observed = attach_listens(targets, pairs, reviews, events, coverage)
    track = observed.iloc[0]
    assert track.observed_recordings == 2
    assert track.prior_listens_mean == track.prior_listens_median == 1
    assert track.prior_listens_max == 2
    assert track.recent_90d_listens == track.unique_listeners_90d == 1
    assert track.popularity_growth == 0
    assert observed.has_listens.tolist() == [1, 0, 0]
    report = match_report(pilot_sample(targets, size=1), observed, pairs, "lastfm", reviews, True)
    measured = report.loc[report.provider.eq("lastfm")].set_index("metric")
    assert measured.loc["tracks_with_listens", "rate"] == 0.5
    assert measured.loc["matched_prior_tracks", "rate"] == 1
    # Unverifiable event timing cannot turn a missing count into zero.
    events.loc[0, "available_at"] = None
    coverage.loc[1, "end_at"] = "2014-12-31"
    failed = attach_listens(targets, pairs, reviews, events, coverage)
    assert np.isnan(failed.prior_listens_mean.iloc[0])
    assert failed.has_listens.sum() == 0


def test_unresolved_or_target_recording_is_excluded():
    catalog, manifest, matches = example()
    targets, pairs = catalog_history(manifest, catalog)
    matches.loc[0, "recording_key"] = "c"
    matches.loc[1, "status"] = "ambiguous"
    reviews = reviewed_matches(matches, catalog)
    coverage = pd.DataFrame({"recording_key": ["b", "c"], "start_at": ["2013-12-10"] * 2,
                             "end_at": ["2015-01-01"] * 2})
    events = pd.DataFrame(columns=["recording_key", "listened_at", "available_at"])
    assert not attach_listens(targets, pairs, reviews, events, coverage).has_listens.any()
    matches.loc[0, "artist_key"] = "another"
    assert reviewed_matches(matches, catalog).status.eq("ambiguous").all()


def test_identity_check_is_not_a_measurement_of_missing_track_coverage():
    catalog, manifest, matches = example()
    targets, pairs = catalog_history(manifest, catalog)
    reviews = reviewed_matches(matches.iloc[[2]].assign(recording_key=None), catalog)
    report = match_report(pilot_sample(targets, size=1), targets, pairs, "listenbrainz", reviews)
    measured = report.loc[report.provider.eq("listenbrainz")].set_index("metric")
    assert measured.loc["identified_artists", "rate"] == 1
    assert measured.loc["matched_prior_tracks", "status"] == "unavailable"
    assert measured.loc["tracks_with_listens", "status"] == "unavailable"
