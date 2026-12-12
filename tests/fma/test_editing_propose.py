import numpy as np
import pytest

from music_popularity.fma.editing.propose import (
    band_db, effects, manual_observation, observe, reference_distance, reference_effect,
)
from music_popularity.fma.editing.render import apply_effect
from music_popularity.fma.editing.source import Audio


def _mix(high=(), low_mid=(), rate=24000):
    time = np.arange(rate * 30) / rate
    signal = 0.2 * np.sin(2 * np.pi * 800 * time)
    for pitch, spans in [(6100, high), (290, low_mid)]:
        amp = np.full(time.shape, 0.04)
        for left, right in spans:
            amp[(time >= left) & (time < right)] = 0.12
        signal += amp * np.sin(2 * np.pi * pitch * time)
    # A mono average would cancel all evidence, including both variable bands.
    return Audio(np.column_stack((signal, -signal)), rate, start_frame=rate * 30)


def test_sustained_observations_are_relative_to_clip_and_respond_to_actual_eq():
    audio = _mix(high=[(3, 10)], low_mid=[(17, 21)])
    high, low = observe(audio)
    assert high.band == "high" and high.frequency == 5657
    assert low.band == "low_mid" and low.frequency == 283
    assert high.start <= 3 < high.end <= low.start <= 17 < low.end <= audio.duration
    assert high.measured_db - high.baseline_db >= 2.0
    assert "높습니다" in high.description
    for item in (high, low):
        down, up = effects(item)
        assert (down.gain_db, up.gain_db) == (-1.5, 1.5)
        rendered = [apply_effect(audio, effect, item.start, item.end) for effect in (down, up)]
        before, after = [band_db(track, item.start, item.end, item.band) for track in rendered]
        assert before < item.measured_db < after
    assert effects(low, direction=-1)[0].gain_db == -3


def test_insufficient_evidence_or_missing_context():
    steady = _mix()
    assert not observe(steady)
    assert not observe(_mix(high=[(8, 9)]))
    assert not observe(_mix(rate=12000))
    silence = steady.with_pcm(np.zeros_like(steady.pcm))
    assert manual_observation(silence, 0, 10, "high") is None
    assert band_db(silence, 0, 10, "low_mid") is None
    assert reference_effect(silence, steady, 0, 10) is None
    item = manual_observation(steady, 0, 30, "low_mid")
    assert item.baseline_db is None and "전체 대비" in item.description
    assert effects(item, direction=1)[0].gain_db == 1.5
    with pytest.raises(ValueError, match="강도"):
        effects(item, strength=4.0)


def test_reference_matching_uses_relative_power_and_requires_a_measured_difference():
    audio = _mix()
    assert reference_effect(audio, audio.with_pcm(0.25 * audio.pcm), 0, 30) is None
    target = _mix(high=[(0, 30)], rate=44100)
    item, = observe(audio, reference=target)
    assert "참조곡" in item.basis and "낮습니다" in item.description
    effect = reference_effect(audio, target, 0, 30)
    assert 0 < effect.gain_db <= 3
    edited = apply_effect(audio, effect, 0, 30)
    assert reference_distance(edited, target, 0, 30) < reference_distance(audio, target, 0, 30)


def test_model_explanation_only_reorders_measured_intervals():
    audio = _mix(high=[(3, 7)], low_mid=[(14, 21)])
    measured = observe(audio)
    assert [item.band for item in measured] == ["low_mid", "high"]
    shap = {"status": "completed", "converged": False,
            "group_names": ["spectral_centroid", "genre"], "values": [-0.75, 0.1]}
    methods = {"group-shap": shap}
    assert observe(audio, {"methods": methods}) == measured
    shap["converged"] = True
    assert observe(audio, {"methods": methods}) == measured[::-1]
    values = np.zeros((128, 1292))
    cam = {"status": "completed", "values": values}
    assert observe(audio, {"methods": {"gradcam": cam}}) == measured
    values[:, 200] = 1
    assert observe(audio, {"methods": {"gradcam": cam}}) == measured[::-1]
