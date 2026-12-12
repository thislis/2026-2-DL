"""Exercise the isolated Cover worker without ACE-Step weights or network calls."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from music_popularity.fma.editing import cover
from music_popularity.fma.editing.source import Audio


def _audio(seconds=10, rate=22050):
    t = np.arange(seconds * rate) / rate
    return Audio((.1 * np.sin(2 * np.pi * 220 * t))[:, None], rate, 477)


def _options(**kwargs):
    params = dict(prompt="Jazz piano", strength=.5, seed=32, key="A minor", bpm=85.8,
                  checkpoint=lambda state, message: None)
    params.update(kwargs)
    return params


def _install_mock(root, monkeypatch):
    root.mkdir()
    for item in cover.REQUIRED:
        asset = root / item
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.touch()
    package = root / "acestep"
    (package / "__init__.py").touch()
    (package / "constants.py").write_text('TASK_INSTRUCTIONS = {"cover":"mock instruction"}', encoding="utf8")
    (package / "handler.py").write_text("""
from pathlib import Path

class AceStepHandler:
    device = "cpu"

    def initialize_service(self, project_root, config_path, **kwargs):
        self._ensure_models_present(checkpoint_path=Path(project_root)/"checkpoints", config_path=config_path)
        self._sync_model_code_if_needed(config_path, Path(project_root)/"checkpoints")
        return "ok", True
""", encoding="utf8")
    (package / "inference.py").write_text("""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

GenerationParams = GenerationConfig = SimpleNamespace

class Tensor:
    def __init__(self, array):
        self.array = array
    def detach(self): return self
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.array

def generate_music(handler, lm, params, config, save_dir):
    assert lm is None and save_dir is None and params.task_type == "cover"
    assert params.instruction == "mock instruction" and params.instrumental
    assert params.keyscale == "A minor" and params.bpm == 86 and params.lyrics == "[Instrumental]"
    assert params.audio_cover_strength == .6 and params.inference_steps == 8
    assert config.batch_size == 1 and not config.use_random_seed and config.seeds == [32]
    assert not params.thinking and not params.enable_normalization
    assert Path(params.src_audio).read_bytes()[:4] == b"RIFF"
    assert Path(params.reference_audio).read_bytes()[:4] == b"RIFF"
    assert os.environ["HF_HUB_OFFLINE"] == "1" and "HF_TOKEN" not in os.environ
    try:
        sys.audit("socket.connect", None)
    except PermissionError:
        pass
    else:
        raise RuntimeError("worker allowed socket connection")
    if params.caption == "sleep":
        import time
        time.sleep(30)
    assert params.caption == "Jazz piano"
    t = np.arange(48000*10+480) / 48000
    tensor = Tensor(.03*np.sin(2*np.pi*440*np.stack([t,t])))
    return SimpleNamespace(success=True, audios=[{"sample_rate":48000, "tensor":tensor}])
""", encoding="utf8")
    monkeypatch.setenv("FMA_ACE_STEP_ROOT", str(root))
    monkeypatch.setenv("FMA_ACE_STEP_PYTHON", sys.executable)
    monkeypatch.setenv("FMA_ACE_STEP_DEVICE", "cpu")
    monkeypatch.setenv("HF_TOKEN", "unused-test-value")


def test_missing_install_bypass_and_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("FMA_ACE_STEP_ROOT", str(tmp_path))
    source = _audio()
    assert not cover.available()
    with pytest.raises(RuntimeError, match="cover-setup"):
        cover.generate(source, **_options())
    result, info = cover.generate(source, **_options(strength=0))
    assert result is source and info["bypass"]
    for options in (dict(strength=float("nan")), dict(seed=-1), dict(prompt=""),
                    dict(reference=_audio(1)), dict(strength=1.1)):
        with pytest.raises(ValueError):
            cover.generate(source, **_options(**options))


def test_real_worker_with_mock_model(monkeypatch, tmp_path):
    _install_mock(tmp_path / "mock", monkeypatch)
    monkeypatch.setattr(cover.tempfile, "tempdir", str(tmp_path))
    assert cover.available()
    source = _audio()
    result, diagnostics = cover.generate(source, **_options(reference=_audio(2), instrumental=True))
    assert diagnostics["actual_device"] == "cpu"
    assert diagnostics["tail_adjustment_frames"] in (-220, -221)
    assert diagnostics["sample_rate"] == 48000
    assert "Jazz piano" not in json.dumps(diagnostics, allow_nan=False)
    assert not list(tmp_path.glob("fma-cover-*"))
    assert result.pcm.shape == source.pcm.shape and result.rate == source.rate
    assert result.start_frame == source.start_frame
    assert result.pcm.std() == pytest.approx(source.pcm.std(), rel=1e-4)
    assert not np.array_equal(result.pcm, source.pcm)


def test_cancel_worker_removes_audio(monkeypatch, tmp_path):
    _install_mock(tmp_path / "mock", monkeypatch)
    monkeypatch.setattr(cover.tempfile, "tempdir", str(tmp_path))
    calls = []

    def stop(state, message):
        calls.append(state)
        if len(calls) == 4:
            raise InterruptedError("cancelled")

    with pytest.raises(InterruptedError, match="cancelled"):
        cover.generate(_audio(), **_options(reference=_audio(2), instrumental=True,
                                           prompt="sleep", checkpoint=stop))
    assert not list(tmp_path.glob("fma-cover-*"))


@pytest.mark.parametrize("samples, rate, fill", [(100, 48000, .1), (480000, 48000, 0),
                                                (480000, 48000, np.nan), (480000, 24000, .1)])
def test_invalid_waveforms_are_rejected(monkeypatch, samples, rate, fill):
    monkeypatch.setattr(cover, "_run", lambda *args: (np.full((samples, 1), fill), {"sample_rate": rate}))
    with pytest.raises(ValueError):
        cover.generate(_audio(), **_options())
