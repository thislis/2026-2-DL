import io

import numpy as np
import pytest
import soundfile as sf

from music_popularity.fma.editing.measure import match_loudness, measure_loudness
from music_popularity.fma.editing.render import Effect, apply_effect, blend
from music_popularity.fma.editing.source import Audio, read_audio


def _tone(rate, frequency, duration=1.0, phase=0.0):
    time = np.arange(round(rate * duration)) / rate
    return np.sin(2 * np.pi * frequency * time + phase).astype(np.float32)


@pytest.mark.parametrize("duration,channels,start,first", [
    (29.0, 1, None, 0), (29.5, 2, None, 0), (30, 1, 0, 0),
    (33, 2, None, 1.5), (33, 2, 3.75, 3.75),
])
def test_native_excerpt_and_float_roundtrip(tmp_path, duration, channels, start, first):
    rate = 32000
    left = 1.1 * _tone(rate, 231, duration)
    pcm = np.column_stack([left, -left])[:, :channels]
    path = tmp_path / "test.wav"
    sf.write(path, pcm, rate, subtype="FLOAT")
    result = read_audio(path, start)
    assert result.rate == rate and result.start == first
    assert result.pcm.dtype == np.float32
    np.testing.assert_array_equal(result.pcm, pcm[round(first * rate):round((first + 30) * rate)])
    np.testing.assert_array_equal(read_audio(io.BytesIO(result.wav()), 0).pcm, result.pcm)


def test_invalid_sources_and_segments():
    clip = Audio(np.zeros((30000, 2)), 1000).wav()
    for invalid in (-1, float("nan"), 1.1):
        with pytest.raises(ValueError, match="구간"):
            read_audio(clip, invalid)
    with pytest.raises(ValueError, match="디코딩"):
        read_audio(b"invalid")
    with pytest.raises(ValueError, match="길이"):
        read_audio(Audio(np.zeros((28000, 2)), 1000).wav())
    with pytest.raises(ValueError, match="NaN"):
        Audio(np.array([[1, float("nan")]]), 44100)
    multichannel = io.BytesIO()
    sf.write(multichannel, np.zeros((30000, 4)), 1000, format="WAV")
    with pytest.raises(ValueError, match="스테레오"):
        read_audio(multichannel)


@pytest.mark.parametrize("kind,tone,frequency,expected_db", [
    ("bell", 300, 300, 3.0),
    ("shelf", 4500, 4500, 1.5),
    ("shelf", 100, 4500, 0.0),
    ("shelf", 18000, 4500, 3.0),
])
def test_eq_response_and_untouched_boundaries(kind, tone, frequency, expected_db):
    rate = 48000
    pcm = np.column_stack([_tone(rate, tone), np.zeros(rate)])
    original = Audio(pcm, rate)
    processed = apply_effect(original, Effect(kind, 3.0, frequency), 0.1, 0.9)
    region = slice(9600, 38400)
    ratio = np.linalg.norm(processed.pcm[region]) / np.linalg.norm(original.pcm[region])
    assert 20 * np.log10(ratio) == pytest.approx(expected_db, abs=0.02)
    assert not processed.pcm[:, 1].any()
    np.testing.assert_array_equal(processed.pcm[:4801], original.pcm[:4801])
    np.testing.assert_array_equal(processed.pcm[43199:], original.pcm[43199:])
    zero = apply_effect(original, Effect(kind, 0, frequency), 0.1, 0.9)
    np.testing.assert_allclose(zero.pcm, original.pcm, atol=1e-6, rtol=0)


def test_gain_only_changes_target_stem_inside_selected_region():
    rate = 44100
    stem = _tone(rate, 250)[:, None]
    protected = _tone(rate, 500)[:, None]
    source = Audio(stem + protected, rate, start_frame=12345)
    gain = 1.5
    result = apply_effect(source, Effect("gain", gain), 0.2, 0.8, stem)
    assert result.start_frame == 12345
    center = slice(12000, 30000)
    np.testing.assert_allclose(result.pcm[center], protected[center] + stem[center] * 10 ** (gain / 20),
                               atol=5e-7)
    np.testing.assert_array_equal(apply_effect(source, Effect("gain", 0), 0, 1, stem).pcm, source.pcm)
    with pytest.raises(ValueError, match="구간"):
        blend(source, stem, -1, 1)
    with pytest.raises(ValueError, match="채널"):
        apply_effect(source, Effect("gain", gain), 0, 1, stem[:, 0])
    with pytest.raises(ValueError, match="주파수"):
        apply_effect(source, Effect("bell", 2, rate / 2), 0, 1)


def test_ebu_tech_3341_stereo_loudness_and_intersample_peak():
    # Synthesized EBU Tech 3341 cases 1 and 16, the latter peaks between samples.
    rate = 48000
    wave = _tone(rate, 1000, 20) * 10 ** (-23 / 20)
    level, _ = measure_loudness(Audio(np.column_stack([wave, wave]), rate))
    assert level == pytest.approx(-23, abs=0.1)
    high = 0.5 * _tone(rate, rate / 4, phase=np.pi / 4)
    high[:480] *= np.linspace(0, 1, 480)
    high[-480:] *= np.linspace(1, 0, 480)
    _, peak = measure_loudness(Audio(np.column_stack([high, high]), rate))
    assert -6.4 <= peak <= -5.8


def test_loudness_match_equivalent_gain_controls_and_true_peak_ceiling():
    rate = 44100
    signal = _tone(rate, 1000)
    original = Audio(np.column_stack([signal, -signal]), rate)
    tracks = [original, original.with_pcm(original.pcm * 10 ** (-1.5 / 20))]
    processed, metrics = match_loudness(tracks)
    assert len(metrics) == 2
    assert metrics[0]["gain_db"] <= -1
    assert metrics[1]["gain_db"] - metrics[0]["gain_db"] == pytest.approx(1.5, abs=1e-4)
    assert abs(metrics[0]["lufs"] - metrics[1]["lufs"]) <= 0.2
    assert max(row["peak_dbtp"] for row in metrics) <= -1.0
    np.testing.assert_allclose(processed[0].pcm, processed[1].pcm, atol=1e-6, rtol=0)
    with pytest.raises(ValueError, match="무음"):
        match_loudness([original, original.with_pcm(np.zeros_like(original.pcm))])
    with pytest.raises(ValueError, match="일치"):
        match_loudness([original, Audio(original.pcm, rate, 1)])
