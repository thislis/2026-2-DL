import json

import numpy as np
import pytest

from music_popularity.fma.editing.music_metrics import analyze, compare_music
from music_popularity.fma.editing.source import Audio


def _music(notes=(60, 64, 67), *, bpm=None, rate=22050, phase=.22, accent=True):
    times = np.arange(12 * rate) / rate
    # Different gains make the dominant pitch unambiguous.
    pcm = sum((.14 - .025 * i) * np.sin(2 * np.pi * 440 * 2 ** ((note - 69) / 12) * times)
              for i, note in enumerate(notes))
    if bpm:
        for i, beat in enumerate(np.arange(phase, 12, 60 / bpm)):
            pcm[round(rate * beat)] += .6 if accent and i % 4 == 0 else .25
    return Audio(np.column_stack([pcm, -pcm]), rate, start_frame=rate * 18)


@pytest.mark.parametrize("bpm", [90., 120., 175.])
def test_music_analysis_finds_pulse_and_triad_in_antiphase_channels(bpm):
    item = analyze(_music(bpm=bpm))
    json.dumps(item, allow_nan=False)
    assert item["bpm"] == pytest.approx(bpm, abs=.25)
    assert item["downbeat"] == pytest.approx(.22, abs=.03)
    assert item["downbeat_reliable"] and 0 < item["beat_confidence"] <= 1
    assert item["beats"][0] == pytest.approx(.22, abs=.03)
    assert item["key"] == "C Major"
    assert item["chords"] == [{"start": 0, "end": 12, "label": "C"}]
    assert 250 < item["centroid_hz"] < 600
    assert item["crest_db"] > 0
    assert item["dynamic_range_db"] >= 0


def test_steady_audio_and_equal_pulses_are_not_confident_downbeats():
    assert not analyze(_music(bpm=120., accent=False))["downbeat_reliable"]
    item = analyze(_music((57, 60, 64), rate=16000))
    assert item["key"] == "A Minor"
    assert item["bpm"] is None and not item["beats"]
    assert item["chords"][0]["label"] == "Am"


def test_comparisons_measure_time_aligned_evidence_and_spectral_reference():
    source = _music(bpm=120)
    before = analyze(source)
    softer = analyze(source.with_pcm(.5 * source.pcm))
    shifted = analyze(_music((62, 66, 69), bpm=120, phase=.4))
    same = compare_music(before, softer)
    for key in ("chroma_similarity", "melody_similarity", "chord_similarity",
                "beat_similarity", "tone_similarity"):
        assert same[key] == pytest.approx(1.)
    assert same["key_match"] and same["bpm_difference"] == 0
    assert same["reference_before"] is None and same["reference_after"] is None
    result = compare_music(before, shifted, reference=shifted)
    json.dumps(result, allow_nan=False)
    assert result["chroma_similarity"] < .05
    assert result["melody_similarity"] == result["chord_similarity"] == 0
    assert result["beat_similarity"] == 0
    assert result["chord_coverage"] == pytest.approx(1.)
    assert not result["key_match"]
    assert result["reference_after"] > result["reference_before"]


def test_silence_and_missing_evidence_are_not_perfect_preservation():
    silent = analyze(Audio(np.zeros((16000, 1)), 8000))
    assert not silent["downbeat_reliable"] and silent["bpm"] is None
    assert silent["key"] == "미확인" and silent["chords"][0]["label"] == "N"
    assert silent["centroid_hz"] is None and silent["high_ratio"] is None
    result = compare_music(silent, silent, silent)
    json.dumps(result, allow_nan=False)
    assert all(v is None for k, v in result.items() if not k.endswith("_coverage"))
    assert result["chord_coverage"] == result["melody_coverage"] == result["chroma_coverage"] == 0
    with pytest.raises(ValueError, match="길이"):
        compare_music(silent, analyze(_music()))
    with pytest.raises(ValueError, match="8 kHz"):
        analyze(Audio(np.zeros((22050, 1)), 2000))


def test_chord_sequence_uses_clip_relative_seconds_and_explicit_gaps():
    c = _music()
    a_minor = _music((57, 60, 64))
    excerpt = np.concatenate([c.pcm[:c.rate * 4], np.zeros((c.rate * 2, 2)), a_minor.pcm[:c.rate * 6]])
    analysis = analyze(c.with_pcm(excerpt))
    chords = analysis["chords"]
    assert [item["label"] for item in chords] == ["C", "N", "Am"]
    assert chords[0]["start"] == 0
    assert chords[-1]["end"] == c.duration
    assert .75 < compare_music(analysis, analysis)["chord_coverage"] < 1
