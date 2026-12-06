from pathlib import Path
import time

import numpy as np
import pytest

from music_popularity.fma.gui.jobs import submit
from music_popularity.fma.gui.views import audio_bytes, axes, feature_chart, top_intervals


def test_empty_registry_shows_onboarding(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    config = tmp_path / "gui.toml"
    config.write_text('bundles=[]\ndevice="cpu"\n', encoding="utf-8")
    script = "from music_popularity.fma.gui.app import main\nmain(" + repr(str(config)) + ")"
    app = AppTest.from_string(script).run(timeout=15)
    assert not app.exception
    assert "등록된 모델 묶음이 없습니다" in app.info[0].value
    assert not app.metric


def test_unknown_settings_rejected(tmp_path):
    from music_popularity.fma.gui.app import load_settings
    config = tmp_path / "gui.toml"
    config.write_text("unrecognized=true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="알 수 없는"):
        load_settings(config)


def test_job_result_and_cooperative_cancel():
    def work(job):
        job.checkpoint("predicting", "predict")
        return {"value": 3}
    job = submit("one", work)
    job.future.result(timeout=10)
    assert job.snapshot()["state"] == "completed"
    assert job.result == {"value": 3}
    def cancelled(job):
        job.cancel_event.set()
        job.checkpoint("explaining", "explain")
    job = submit("two", cancelled)
    job.future.result(timeout=10)
    assert job.snapshot()["state"] == "cancelled"
    assert job.result is None


def test_padding_never_creates_listening_interval():
    times = np.arange(8) * .25
    importance = np.array([1, 1, 2, 2, 1e6, 1e6, 1e6, 1e6])
    intervals = top_intervals(importance, times, np.array([True] * 4 + [False] * 4))
    assert intervals == [(0.0, 1.0)]


def test_axes_are_filter_centres_and_audio_preserves_silence():
    import io
    import librosa
    import soundfile as sf
    from types import SimpleNamespace
    bundle = SimpleNamespace(preprocess={"hop_length": 512, "fmin": 0, "fmax": 11025})
    clip = SimpleNamespace(mel=np.zeros((1, 128, 3)), sample_rate=22050)
    times, frequencies = axes(bundle, clip)
    edges_and_centres = librosa.mel_frequencies(n_mels=130, fmin=0, fmax=11025, htk=False)
    np.testing.assert_allclose(frequencies, edges_and_centres[1:-1])
    assert frequencies[0] > 0 and frequencies[-1] < 11025
    np.testing.assert_allclose(times, np.arange(3) * 512 / 22050)
    waveform, rate = sf.read(io.BytesIO(audio_bytes(np.zeros(1000), 22050)))
    assert rate == 22050 and not np.any(waveform)


def test_waterfall_retains_remainder_and_total():
    values = np.arange(25, dtype=float) / 100
    chart = feature_chart({"values": values, "base_value": 3., "feature_names": [str(i) for i in range(25)]})
    assert chart.data[0].type == "waterfall"
    assert sum(chart.data[0].x[:-1]) == pytest.approx(3 + values.sum())
    assert chart.data[0].measure[-1] == "total"
