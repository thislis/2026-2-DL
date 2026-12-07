"""Pilot cohort selection preserves official splits without reading targets."""

import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def pilot_module():
    script = Path(__file__).resolve().parents[2] / "scripts" / "fma_qa_pilot.py"
    # The executable sets native thread limits; importing it for a selection
    # test must not change the environment of unrelated tests.
    with patch.dict(os.environ):
        module = runpy.run_path(str(script))
    return module


@pytest.fixture
def source_manifest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    records = []
    for split, size in (("training", 1200), ("validation", 200), ("test", 200)):
        # Deliberately skewed genres, including one singleton in each split.
        counts = list(range(1, 16)) + [size - sum(range(1, 16))]
        for genre, count in enumerate(counts):
            for _ in range(count):
                track_id = len(records) + 1
                records.append({
                    "track_id": track_id, "split": split, "genre": f"genre-{genre:02d}",
                    "artist_id": track_id, "album_id": track_id,
                    "listens": track_id * 2, "log_listens": np.log1p(track_id * 2),
                    "actual_duration": 30.0, "audio_hash": f"unique-pcm-{track_id}",
                })
    frame = pd.DataFrame(records).sample(frac=1, random_state=7).reset_index(drop=True)
    directory = Path("data/processed/parent")
    directory.mkdir(parents=True)
    frame.to_parquet(directory / "manifest.parquet", index=False)
    (directory / "provenance.json").write_text(json.dumps({"source": "synthetic", "dataset": "parent"}), encoding="utf-8")
    return frame


def select(module, name, seed=42):
    directory = Path(module["select_pilot"]("parent", name, seed=seed))
    return pd.read_parquet(directory / "manifest.parquet")


def test_pilot_exact_size_genre_coverage_and_parent_subset(pilot_module, source_manifest):
    pilot = select(pilot_module, "pilot")
    assert len(pilot) == 1000
    assert pilot.track_id.is_unique
    assert pilot.split.value_counts().to_dict() == {"training": 800, "validation": 100, "test": 100}
    assert set(pilot.track_id).issubset(source_manifest.track_id)
    for split in ("training", "validation", "test"):
        assert set(pilot.loc[pilot.split.eq(split), "genre"]) == set(
            source_manifest.loc[source_manifest.split.eq(split), "genre"])
    # All columns, including original split and targets, are copied unchanged.
    expected = source_manifest.set_index("track_id").loc[pilot.track_id].reset_index()
    pd.testing.assert_frame_equal(pilot, expected)
    provenance = json.loads(Path("data/processed/pilot/provenance.json").read_text(encoding="utf-8"))
    assert provenance["selection"]["uses_targets"] is False
    assert provenance["selection"]["seed"] == 42
    assert provenance["parent_dataset"] == "parent"
    allocation = pd.read_csv("data/processed/pilot/selection-allocation.csv")
    assert len(allocation) == 48
    assert (allocation.pilot_n >= 1).all()
    assert (allocation.pilot_n <= allocation.parent_n).all()
    assert allocation.pilot_n.sum() == 1000


def test_pilot_fixed_seed_and_input_order_independence(pilot_module, source_manifest):
    first = select(pilot_module, "pilot-a")
    source_manifest.sample(frac=1, random_state=15).to_parquet(
        "data/processed/parent/manifest.parquet", index=False)
    second = select(pilot_module, "pilot-b")
    pd.testing.assert_frame_equal(first, second)
    changed_seed = select(pilot_module, "pilot-c", seed=2026)
    assert set(first.track_id) != set(changed_seed.track_id)


def test_pilot_selection_does_not_depend_on_target(pilot_module, source_manifest):
    first = select(pilot_module, "pilot-original-target")
    changed = source_manifest.copy()
    changed["listens"] = np.random.default_rng(91).integers(0, 1_000_000, len(changed))
    changed["log_listens"] = np.log1p(changed.listens)
    changed.to_parquet("data/processed/parent/manifest.parquet", index=False)
    second = select(pilot_module, "pilot-new-target")
    pd.testing.assert_frame_equal(first[["track_id", "split", "genre"]], second[["track_id", "split", "genre"]])
    assert not first.log_listens.equals(second.log_listens)
