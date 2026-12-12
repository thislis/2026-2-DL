import json

import numpy as np
import pytest

from music_popularity.fma.editing.arrange import STYLES, arrange
from music_popularity.fma.editing.measure import match_loudness
from music_popularity.fma.editing.source import Audio
from music_popularity.fma.editing.stems import Stems


def _stems(rate=16000, channels=2):
    t = np.arange(rate * 4)[:, None] / rate
    pan = np.array([1., .75][:channels])
    parts = {
        name: (.05 * np.sin(2 * np.pi * pitch * t) * pan).astype(np.float32)
        for name, pitch in zip(("vocals", "drums", "bass", "other"), (659, 421, 80, 220))
    }
    residual = (.003 * np.cos(t * 2 * np.pi * 1007) * pan).astype(np.float32)
    return Stems(Audio(sum(parts.values()) + residual, rate, 431), parts, "uploaded", {})


def _arrange(stems, **kwargs):
    params = dict(genre="Electronic", strength=1., bpm=120., downbeat=.125,
                  parts=("drums", "bass", "other"))
    return arrange(stems.audio, stems, **{**params, **kwargs})


@pytest.mark.parametrize("genre,style", [(g, s) for g in STYLES for s in STYLES[g]])
def test_arrangements_preserve_grid_and_are_serializable(genre, style):
    stems = _stems()
    rendered, info = _arrange(stems, genre=genre, style=style)
    assert rendered.rate == stems.audio.rate and rendered.start_frame == 431
    assert rendered.pcm.shape == stems.audio.pcm.shape
    assert np.array_equal(rendered.pcm[[0, -1]], stems.audio.pcm[[0, -1]])
    assert not info["skipped"]
    assert len(info["parts"]) == 3
    assert all(p["change_rms"] > 1e-4 for p in info["parts"].values())
    assert np.max(np.abs(rendered.pcm)) < 1.
    json.dumps(info, allow_nan=False)


def test_kick_times_downbeat_and_repeatability():
    stems = _stems(rate=44100, channels=1)
    rendered, info = _arrange(stems, parts=("drums",))
    assert info["parts"]["drums"]["kick_seconds"] == list(np.arange(.125, 4, .5))
    # Verify the kick on the actual waveform, independently of the event log.
    drums = (rendered.pcm - stems.audio.pcm + stems.parts["drums"]).ravel()
    for kick in np.arange(.125, 4, .5):
        start = round(kick * rendered.rate)
        assert np.std(drums[start:start + 2205]) > 2 * np.std(drums[start - 2205:start])
    again, _ = _arrange(stems, parts=("drums",))
    other_seed, _ = _arrange(stems, parts=("drums",), seed=7)
    assert np.array_equal(again.pcm, rendered.pcm)
    assert not np.array_equal(other_seed.pcm, rendered.pcm)
    _, levels = match_loudness([stems.audio, rendered])
    assert abs(levels[1]["lufs"] - levels[0]["lufs"]) <= .2
    assert max(row["peak_dbtp"] for row in levels) <= -1


def test_bypass_strength_and_unselected_sources():
    stems = _stems()
    original = stems.audio.pcm.copy()
    muted, _ = _arrange(stems, strength=0.)
    assert np.array_equal(muted.pcm, original)
    wet, _ = _arrange(stems)
    half, _ = _arrange(stems, strength=.5)
    np.testing.assert_allclose(half.pcm, .5 * (original + wet.pcm), atol=1e-7)
    # An arbitrary extra vocal or master residual should pass through exactly.
    extra = .5 * stems.parts["vocals"]
    more = Stems(stems.audio.with_pcm(original + extra),
                 {**stems.parts, "vocals": stems.parts["vocals"] + extra}, "uploaded", {})
    wet_more, _ = _arrange(more)
    np.testing.assert_allclose(wet_more.pcm - wet.pcm, extra, atol=1e-7)
    np.testing.assert_array_equal(stems.audio.pcm, original)


def test_realized_bass_harmonics_follow_dry_pitch():
    stems = _stems(rate=22050)
    wet, _ = _arrange(stems, parts=("bass",))
    bass = (wet.pcm - stems.audio.pcm + stems.parts["bass"])[:, 0]
    spectrum = np.abs(np.fft.rfft(bass[22050:44100]))
    assert np.argmax(spectrum) == 80
    assert spectrum[160] > .01 * spectrum[80]
    assert spectrum[240] > .01 * spectrum[80]


def test_missing_and_quiet_parts_and_cancellation():
    stems = _stems()
    stems.parts["bass"].fill(0)
    wet, info = _arrange(stems, parts=("bass",))
    np.testing.assert_array_equal(wet.pcm, stems.audio.pcm)
    assert "bass" in info["skipped"]
    del stems.parts["bass"]
    with pytest.raises(ValueError, match="스템"):
        _arrange(stems, parts=("bass",))

    def cancel(*_):
        raise InterruptedError

    with pytest.raises(InterruptedError):
        _arrange(stems, checkpoint=cancel)


def test_duplicated_estimated_part_is_held():
    stems = _stems()
    stems.origin = "htdemucs"
    stems.parts["drums"] = .5 * stems.audio.pcm
    wet, info = _arrange(stems, parts=("drums",))
    assert "너무 비슷" in info["skipped"]["drums"]
    np.testing.assert_array_equal(wet.pcm, stems.audio.pcm)


@pytest.mark.parametrize("bad", [
    {"genre": "unknown"}, {"genre": "Jazz", "style": "House"}, {"parts": ()},
    {"parts": ("vocals",)}, {"parts": ("drums", "drums")}, {"bpm": 0},
    {"downbeat": -1}, {"downbeat": 4}, {"strength": 1.05}, {"seed": -4},
])
def test_invalid_settings(bad):
    with pytest.raises(ValueError):
        _arrange(_stems(), **bad)
