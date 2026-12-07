import importlib
import json
import threading

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.common import file_hash
from music_popularity.fma.data.extract import extract


def test_parallel_order_statistics_and_resume_are_identical(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("music_popularity.fma.data.extract")
    calls = []

    def decode(path, config, segment_start):
        calls.append((path, threading.current_thread().name))
        value = float(path.split("-")[-1])
        return np.full(661500, value, np.float32), 661500, 0, "fixture", {}

    monkeypatch.setattr(module, "decode_audio", decode)
    monkeypatch.setattr(module, "file_hash", lambda p: "fixture" if str(p).startswith("value-") else file_hash(p))
    monkeypatch.setattr(module, "extract_acoustic", lambda wave, valid, c: np.full(148, wave[0], np.float32))
    monkeypatch.setattr(module, "log_mel", lambda wave, c: np.full((128, 1292), wave[0], np.float16))
    config = tmp_path / "features.toml"
    config.write_text("", encoding="utf-8")
    rows = [dict(track_id=i, audio_path=f"value-{i}", source_hash="fixture", valid_samples=661500,
                 split="training" if i < 7 else "validation", genre="Train" if i < 7 else "Holdout")
            for i in range(1, 11)]
    folders = []
    for name, workers in (("serial", 1), ("parallel", 4)):
        folder = tmp_path / "data/processed" / name
        folder.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(folder / "manifest.parquet", index=False)
        calls.clear()
        extract(name, config, workers=workers)
        assert calls[0] == ("value-1", threading.current_thread().name)
        assert len(calls) == 10
        if workers > 1:
            assert any(thread != threading.current_thread().name for _, thread in calls[1:])
        folders.append(folder)
    pd.testing.assert_frame_equal(pd.read_parquet(folders[0] / "acoustic.parquet"),
                                  pd.read_parquet(folders[1] / "acoustic.parquet"))
    with np.load(folders[0] / "stats.npz") as serial, np.load(folders[1] / "stats.npz") as parallel:
        for name in serial.files:
            np.testing.assert_array_equal(serial[name], parallel[name])
    for track_id in range(1, 11):
        with np.load(folders[0] / f"mel-cache/{track_id}.npz") as serial, np.load(folders[1] / f"mel-cache/{track_id}.npz") as parallel:
            for name in serial.files:
                np.testing.assert_array_equal(serial[name], parallel[name])
    marker = folders[1] / "features-complete.json"
    previous = json.loads(marker.read_text(encoding="utf-8"))
    marker.unlink()
    calls.clear()
    extract("parallel", config, workers=2)
    resumed = json.loads(marker.read_text(encoding="utf-8"))
    assert resumed["fingerprint"] == previous["fingerprint"]
    assert resumed["cache_reused"] == 10 and resumed["newly_extracted"] == 0
    assert not calls
    # A resumed cache prefix must still warm lazy DSP on the main thread at
    # the first row that actually needs extraction.
    marker.unlink()
    for track_id in (3, 4):
        next((folders[1] / "feature-work").glob(f"*/{track_id}.npz")).unlink()
    extract("parallel", config, workers=2)
    assert calls[0] == ("value-3", threading.current_thread().name)
    assert len(calls) == 2 and calls[1][1] != threading.current_thread().name


@pytest.mark.parametrize("workers", [0, -1, True, 1.5])
def test_invalid_worker_count_fails_before_accessing_dataset(workers):
    with pytest.raises(ValueError, match="workers"):
        extract("missing", "missing.toml", workers=workers)


def test_extract_cli_passes_worker_count(monkeypatch):
    from music_popularity.fma.cli import main

    module = importlib.import_module("music_popularity.fma.data.extract")
    supplied = {}
    monkeypatch.setattr(module, "extract", lambda **kwargs: supplied.update(kwargs))
    main(["extract", "--dataset", "pilot", "--config", "features.toml", "--workers", "4"])
    assert supplied["workers"] == 4 and supplied["dataset"] == "pilot"
