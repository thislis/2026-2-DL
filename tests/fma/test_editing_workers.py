"""Contracts between the main app and the optional, isolated audio workers."""

from pathlib import Path
import sys

import numpy as np
import pytest

from music_popularity.fma.editing import model_worker, workers
from music_popularity.fma.editing.render import Effect
from music_popularity.fma.editing.source import Audio
from music_popularity.fma.gui.jobs import JobCancelled


def test_separation_restores_native_mono_length_and_level(monkeypatch):
    source = Audio(np.zeros((96001, 1)), 48000)
    source.pcm[1000] = .4

    def model(name, device, arrays, checkpoint):
        mix = arrays["mix"]
        assert mix.shape[0] == 2
        np.testing.assert_array_equal(mix[0], mix[1])
        return {key: mix * 0.25 for key in workers.STEMS}

    monkeypatch.setattr(workers, "_run", model)
    result = workers.separate(source, "htdemucs", "cpu", lambda *_: None)
    assert set(result) == set(workers.STEMS)
    assert all(p.shape == source.pcm.shape for p in result.values())
    assert np.argmax(sum(result.values())) == 1000
    assert sum(result.values()).sum() == pytest.approx(.4, abs=.001)


def test_style_keeps_time_alignment_and_only_uses_target(monkeypatch):
    data = np.zeros((11 * 44100, 1), dtype=np.float32)
    data[-44100:] = 1
    stems = {name: data * (i + 1) for i, name in enumerate(workers.STEMS)}

    def model(name, device, arrays, checkpoint):
        assert name == "stemfx"
        for i, part in enumerate(workers.STEMS):
            assert arrays[part].shape == (2, 441000)
            assert arrays[part][:, -1].tolist() == [i + 1, i + 1]
            np.testing.assert_array_equal(arrays[part], arrays["ref_" + part])
        return {"drums": [{"effect": "sox_gain", "params": {"gain_db": -8}}],
                "bass": [{"effect": "am_gain", "params": {"gain_db": 1}}]}

    monkeypatch.setattr(workers, "_run", model)
    assert workers.style(stems, 44100, stems, 44100, "drums", "cpu", lambda *_: None) == Effect("gain", -3)


def test_unsupported_or_invalid_effects_fall_back():
    chain = [
        {"effect": "sox_overdrive", "params": {"gain_db": 8}},
        {"effect": "sox_gain", "params": {"gain_db": float("nan")}},
        {"effect": "am_peaking_filter", "params": {"gain_db": 2, "center_freq": 4500, "q": 1}},
    ]
    assert workers._first_effect(chain, 8000) is None
    assert workers._first_effect(chain, 44100) == Effect("bell", 2, 4500, 1)
    high = {"effect": "am_high_shelf_filter", "params": {"center_freq": 4200, "q": .9, "gain_db": 8}}
    assert workers._first_effect([high], 44100) == Effect("shelf", 3, 4200, 1)


def test_cancel_reaps_worker_and_discards_audio(tmp_path, monkeypatch):
    script = tmp_path / "delayed.py"
    script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    monkeypatch.setattr(workers, "PYTHON", Path(sys.executable))
    monkeypatch.setattr(workers, "ENTRY", script)
    monkeypatch.setattr(workers, "available", lambda: {"scnet": True})
    monkeypatch.setattr(workers.tempfile, "tempdir", str(tmp_path))
    calls = []

    def cancel(*args):
        calls.append(args)
        if len(calls) > 2:
            raise JobCancelled()

    with pytest.raises(JobCancelled):
        workers._run("scnet", "cpu", {"mix": np.zeros((2, 1000))}, cancel)
    assert list(tmp_path.iterdir()) == [script]


def test_invalid_checkpoint_is_not_loaded(tmp_path):
    bad = tmp_path / "weights.pt"
    bad.write_bytes(b"partial")
    with pytest.raises(ValueError, match="SHA-256"):
        model_worker.verify("stemfx", bad)
    assert model_worker.MODELS["scnet"][1] in workers.version("scnet")
