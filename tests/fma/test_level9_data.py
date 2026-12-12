import hashlib
import json

import pandas as pd
import pytest

from music_popularity.fma.common import object_hash
from music_popularity.fma.level9_data import prepare_cohorts


def manifest(counts, *, genres=None, ids=None):
    n = len(counts)
    ids = list(range(1, n + 1)) if ids is None else ids
    genres = ["Rock"] * n if genres is None else genres
    rows = [(track, "training", genre, plays, 9 if plays >= 9272 else 1)
            for track, genre, plays in zip(ids, genres, counts, strict=True)]
    rows.extend([(10001, "validation", "Rock", 1000, 1), (10002, "test", "Experimental", 45678, 9)])
    return pd.DataFrame(rows, columns=["track_id", "split", "genre", "listens", "stanine_grade"])


def test_cohort_membership_comes_from_training_and_grade9_is_sourced_separately():
    data = manifest([9271, 9272, 9271, 9272], genres=["Experimental", "Experimental", "Rock", "Rock"])
    cohorts = prepare_cohorts(data)
    assert [cohorts[k]["train_ids"] for k in (1, 2, 3, 4)] == [[1, 2, 3, 4], [3, 4], [1, 3], [3]]
    assert cohorts[5]["train_ids"] == [1, 2, 3, 4]  # B retains grade 9 when its gap already fits.
    assert cohorts[6]["train_ids"] == [3, 4]
    assert cohorts[5]["summary"]["grade_counts"]["9"] == 2
    assert cohorts[5]["summary"]["genre_grade_counts"]["Experimental"]["9"] == 1
    assert cohorts[5]["train_ids_sha256"] == object_hash([1, 2, 3, 4])
    json.dumps(cohorts, allow_nan=False)


@pytest.mark.parametrize("size", [7, 8])
def test_paired_removal_keeps_median_breaks_ties_and_is_order_independent(size):
    data = manifest([100] * (size - 2) + [124, 124])
    lower_ids = range(1, (size - 1) // 2 + 1)
    removed_low = min(lower_ids, key=lambda i: hashlib.sha256(f"42:{i}".encode("ascii")).digest())
    expected = set(range(1, size + 1)) - {removed_low, size - 1}
    for order in (data, data.sample(frac=1, random_state=17)):
        result = prepare_cohorts(order)[5]
        assert result["train_ids"] == order.loc[order.track_id.isin(expected), "track_id"].tolist()
        assert result["summary"]["median_listens"] == 100
        assert result["summary"]["relative_gap"] <= 0.05


def test_mean_matching_includes_exact_tolerance_and_excludes_rounded_false_positive():
    exact = prepare_cohorts(manifest([10000, 10000, 11500]))[5]
    above = prepare_cohorts(manifest([10000, 10000, 11501]))[5]
    assert exact["train_ids"] == [1, 2, 3]
    assert exact["summary"]["relative_gap"] == 0.05
    assert above["train_ids"] == [2]


def test_protected_high_track_keeps_unreachable_condition_unavailable():
    # SHA-256("42:468") modulo 100 is zero. The 1000-play track must stay.
    cohorts = prepare_cohorts(manifest([10, 10, 1000], ids=[1, 2, 468]))
    assert cohorts[5]["status"] == "unavailable"
    assert not cohorts[5]["train_ids"]
    assert "No paired removal" in cohorts[5]["reason"]
    assert cohorts[1]["status"] == "ready"
    assert cohorts[1]["train_ids"] == [1, 2, 468]
    json.dumps(cohorts, allow_nan=False)
