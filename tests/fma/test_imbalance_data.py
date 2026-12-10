import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.imbalance_data import COHORT_NAMES, prepare_cohorts


def manifest_fixture():
    records = []

    def add(split, genre, log_listens, grade=5):
        track_id = len(records) + 1
        records.append({
            "track_id": track_id, "split": split, "genre": genre,
            "listens": np.expm1(log_listens), "stanine_grade": grade,
            "artist_id": track_id // 2,
        })
        return track_id

    add("training", "Boundary", 0.5, 8)
    for value in (1.5,) + (3,) * 8 + (4,) * 8 + (5.5,):
        add("training", "Boundary", value)
    add("training", "Boundary", 6.75, 9)
    for value in (3,) * 5 + (4,) * 5 + (12,):
        add("training", "Rock", value)
    for _ in range(4):
        add("training", "Constant", 2)
    for value in (1, 2, 3):
        add("training", "Sparse", value)
    for _ in range(14):
        add("training", "Jazz", 4)

    for split, split_size in (("validation", 20), ("test", 19)):
        start = len(records)
        add(split, "Boundary", 0.25, 8)
        add(split, "Boundary", 0.5)
        add(split, "Boundary", 6.5)
        add(split, "Boundary", 6.75, 9)
        add(split, "Sparse", 40)
        add(split, "Constant", 40)
        add(split, "Unseen", 40)
        for _ in range(split_size - (len(records) - start)):
            add(split, "Rock", 3)

    frame = pd.DataFrame(records).sample(frac=1, random_state=5)
    return frame.set_axis(frame.track_id * 10)


def test_prepare_cohorts_filters_training_and_preserves_full_holdouts(tmp_path):
    frame = manifest_fixture()
    original = frame.copy()
    cohorts, common = prepare_cohorts(frame, tmp_path)
    pd.testing.assert_frame_equal(frame, original)

    thresholds = pd.read_csv(tmp_path / "outlier-thresholds.csv").set_index("genre")
    assert tuple(thresholds.loc["Boundary", ["q1_log1p", "q3_log1p", "lower_log1p", "upper_log1p"]]) == (
        3, 4, 1.5, 5.5,
    )
    assert thresholds.loc["Constant", "status"] == "zero_iqr"
    assert thresholds.loc["Sparse", "status"] == "fewer_than_four_training_tracks"
    assert "Unseen" not in thresholds.index

    saved = json.loads((tmp_path / "cohorts.json").read_text())
    assert saved["selection_seed"] == 42
    assert saved["split_caps"] == {"training": 5, "validation": None, "test": None}
    assert set(cohorts) == set(COHORT_NAMES)
    for key, cohort in cohorts.items():
        for split, positions in cohort.items():
            assert (frame.iloc[positions].split == split).all()
            assert saved["conditions"][COHORT_NAMES[key]][split] == frame.iloc[positions].track_id.tolist()

    outlier_only = frame.iloc[cohorts[True, False]["training"]]
    boundary_train = np.log1p(outlier_only.loc[outlier_only.genre == "Boundary", "listens"])
    assert (boundary_train.min(), boundary_train.max()) == (1.5, 5.5)
    training = frame.iloc[cohorts[True, True]["training"]]
    assert len(training.loc[training.genre == "Rock"]) == 5
    for split in ("validation", "test"):
        expected = np.flatnonzero(frame.split == split)
        rows = frame.iloc[common[split]]
        assert sorted(np.log1p(rows.loc[rows.genre == "Boundary"].listens)) == [0.25, 0.5, 6.5, 6.75]
        assert {"Sparse", "Constant", "Unseen"}.issubset(rows.genre)
        np.testing.assert_array_equal(common[split], expected)
        for cohort in cohorts.values():
            np.testing.assert_array_equal(cohort[split], expected)
        assert saved["common"][split] == frame.iloc[common[split]].track_id.tolist()

    exclusions = pd.read_csv(tmp_path / "track-exclusions.csv")
    assert set(exclusions.split) == {"training"}
    extreme = exclusions.query("cohort == 'outlier' and genre == 'Boundary'")
    assert set(zip(extreme.stanine_grade, extreme.reason)) == {(8, "outlier_lower"), (9, "outlier_upper")}
    counts = pd.read_csv(tmp_path / "genre-counts.csv")
    assert counts.loc[counts.cohort.isin(["baseline", "outlier"]), "genre_cap"].isna().all()
    boundary = counts.query("cohort == 'outlier' and split == 'training' and genre == 'Boundary'").iloc[0]
    assert boundary.original_tracks == 20
    assert boundary.retained_tracks == 18
    assert boundary.excluded_outlier_fraction == 0.1
    assert boundary.excluded_outlier_grade_8 == boundary.excluded_outlier_grade_9 == 1
    assert boundary.retained_artists == outlier_only.loc[outlier_only.genre == "Boundary", "artist_id"].nunique()
    holdout = counts.query("split != 'training'")
    assert holdout.genre_cap.isna().all()
    assert holdout.retained_fraction.eq(1).all()
    assert holdout.excluded_outlier_fraction.eq(0).all()
    assert (tmp_path / "split-counts.csv").is_file()
    assert (tmp_path / "cohort-counts.csv").is_file()


def test_cap_uses_stable_priorities_and_removes_outliers_before_selecting(tmp_path):
    frame = manifest_fixture()
    cohorts, _ = prepare_cohorts(frame, tmp_path / "original")

    def priority(row):
        key = json.dumps([42, row.split, row.genre, row.track_id], separators=(",", ":")).encode()
        return hashlib.sha256(key).digest(), row.track_id

    total = (frame.split == "training").sum()
    for outlier in (False, True):
        eligible = frame.iloc[cohorts[outlier, False]["training"]]
        expected = set()
        for _, genre in eligible.groupby("genre"):
            selected = sorted(genre.itertuples(), key=priority)[:total // 10]
            expected.update(row.track_id for row in selected)
        assert set(frame.iloc[cohorts[outlier, True]["training"]].track_id) == expected

    shuffled = frame.sample(frac=1, random_state=2).assign(listens=10, stanine_grade=9)
    shuffled_cohorts, _ = prepare_cohorts(shuffled, tmp_path / "shuffled")
    assert set(frame.iloc[cohorts[False, True]["training"]].track_id) == set(
        shuffled.iloc[shuffled_cohorts[False, True]["training"]].track_id,
    )


def test_duplicate_track_ids_fail_before_writing_audit(tmp_path):
    frame = manifest_fixture()
    duplicated = pd.concat([frame, frame.iloc[:1]])
    with pytest.raises(ValueError, match="unique, nonmissing integer track IDs"):
        prepare_cohorts(duplicated, tmp_path)
    assert not list(tmp_path.iterdir())
