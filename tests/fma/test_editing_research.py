import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from music_popularity.fma.editing.research import (
    midi_drums, preference_edit, preference_round, replace_drums,
)
from music_popularity.fma.editing.source import Audio
from music_popularity.fma.editing.stems import Stems


def _beat(rate, frequency):
    seconds = np.arange(rate // 2) / rate
    return (.2 * np.sin(2 * np.pi * frequency * seconds) * np.exp(-seconds * 18)).astype(np.float32)


@pytest.fixture
def parts():
    rate = 16000
    drums = np.tile(_beat(rate, 110), 12)[:, None]
    rest = (.1 * np.sin(2 * np.pi * 550 * np.arange(len(drums)) / rate)).astype(np.float32)[:, None]
    return Stems(Audio(drums + rest, rate), {"drums": drums, "rest": rest}, "uploaded", {})


@pytest.mark.parametrize("bars", (1, 2))
def test_drum_change_preserves_rest_and_timeline(parts, bars):
    rate = parts.audio.rate
    loop = Audio(np.tile(_beat(rate, 70), bars * 4)[:, None], rate)
    edited, info = replace_drums(parts, loop, 1, 120, bars)
    first, stop = info["first"], info["stop"]
    assert first == rate and stop == (1 + 2 * bars) * rate
    np.testing.assert_array_equal(edited.pcm[:first], parts.audio.pcm[:first])
    np.testing.assert_array_equal(edited.pcm[stop:], parts.audio.pcm[stop:])
    middle = slice(first + 600, stop - 600)
    expected = parts.part("rest")[middle] + info["scale"] * loop.pcm[600:-600]
    np.testing.assert_allclose(edited.pcm[middle], expected, atol=1e-7)
    assert all(info["replacement_hits"])


def test_bad_length_or_shifted_downbeat_rejected(parts):
    rate = parts.audio.rate
    sound = np.tile(_beat(rate, 70), 4)[:, None]
    with pytest.raises(ValueError, match="프레임"):
        replace_drums(parts, Audio(sound[:-1], rate), 1, 120, 1)
    with pytest.raises(ValueError, match="어택"):
        replace_drums(parts, Audio(np.roll(sound, rate // 4, axis=0), rate), 1, 120, 1)
    with pytest.raises(ValueError, match="벗어"):
        replace_drums(parts, Audio(sound, rate), 5, 120, 1)


@pytest.fixture
def research_cli(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2] / "scripts")
    import fma_edit_research

    return fma_edit_research


@pytest.mark.parametrize("kind,output", [("stanine", "expected_grade"),
                                         ("regression", "predicted_log_listens")])
def test_genre_comparison_separates_label_audio_and_interaction(research_cli, monkeypatch, kind, output):
    bundle = argparse.Namespace(kind=kind, genre_vocab={"UNK": 0, "Pop": 2})
    tracks = [object(), object(), object()]
    versions = ["original", "A", "B"]
    scores = {"unknown": [3, 5, 4], "Pop": [4, 7, 4]}

    def predict(model, genre, inputs):
        assert model is bundle and inputs is tracks
        return [{output: score, "valid_samples": 100, "clip_hash": str(i)}
                for i, score in enumerate(scores[genre])]

    monkeypatch.setattr(research_cli, "paired_predictions", predict)
    compute = research_cli.research_predictions
    fixed = compute(bundle, "unknown", None, tracks, versions)
    result = compute(bundle, "unknown", "Pop", tracks, versions)
    assert fixed == {"predictions": result["predictions"]}
    comparison = result["genre_comparison"]
    assert comparison["output"] == output
    assert comparison["effects"]["A"] == dict(audio=2, label=1, audio_at_target=3, interaction=1, total=4)
    assert comparison["effects"]["B"] == dict(audio=1, label=1, audio_at_target=0, interaction=-1, total=1)
    for invalid in ("unknown", "UNK", "Typo"):
        with pytest.raises(ValueError, match="장르"):
            compute(bundle, "unknown", invalid, tracks, versions)


def test_stable_audio_worker_with_stub_model(parts, tmp_path, monkeypatch, research_cli):
    args = argparse.Namespace(stable_audio=tmp_path, stable_python=Path(sys.executable),
                              seed=42, device="cpu", prompt="tight kit", bpm=120, bars=1,
                              start=1, sample=[], midi=None)
    with pytest.raises(ValueError, match="model_config.json"):
        research_cli.render_loop(parts, args)
    config = {"sample_rate": 44100, "model": {"conditioning": {"configs": [
        {"type": "t5gemma", "config": {"repo_id": "unused", "subfolder": "unused"}},
    ]}}}
    (tmp_path / "model_config.json").write_text(json.dumps(config))
    (tmp_path / "t5gemma").mkdir()
    for name in ("model.safetensors", "t5gemma/config.json", "t5gemma/model.safetensors",
                 "t5gemma/tokenizer.json"):
        (tmp_path / name).touch()

    # Run the real isolated process and exchange .npy files. Stub only the model package.
    package = tmp_path / "stable_audio_3"
    package.mkdir()
    (package / "loading_utils.py").write_text("""
from types import SimpleNamespace
from pathlib import Path
def load_diffusion_cond(config, weights, device, model_half):
    encoder = config['model']['conditioning']['configs'][0]['config']
    assert not encoder['repo_id'] and not encoder['subfolder']
    assert Path(encoder['model_path']) == Path(weights).parent / 't5gemma'
    return SimpleNamespace()
""")
    (package / "__init__.py").write_text("""
import os
class StableAudioModel:
    def __init__(self, model, config, device, model_half):
        assert os.environ['HF_HUB_OFFLINE'] == '1'
    def generate(self, **kwargs):
        rate, drums = kwargs['inpaint_audio']
        assert rate == 44100 and drums.shape == (2, 6 * rate)
        assert kwargs['seed'] == 42 and '120 BPM' in kwargs['prompt']
        assert kwargs['inpaint_mask_start_seconds'] == 1
        assert kwargs['inpaint_mask_end_seconds'] == 3
        assert int(rate * kwargs['duration']) == 6 * rate
        # Opposite polarity everywhere will expose any edits outside the mask.
        return -drums[None]
""")
    run = subprocess.run

    def stub_model(command, **options):
        assert command[1] == "-I"
        init = ("import sys, runpy\nsys.path.insert(0, sys.argv[1])\n"
                "runpy.run_path(sys.argv[2], run_name='__main__')")
        return run([*command[:2], "-c", init, str(tmp_path), command[2]], **options)

    monkeypatch.setattr(subprocess, "run", stub_model)
    edits, details = research_cli.render_loop(parts, args)
    original = parts.audio
    pcm = edits["replacement"].pcm
    assert all(details["replacement_hits"])
    assert "model.safetensors" in details["stable_audio_3_small_music"]["hashes"]
    np.testing.assert_array_equal(pcm[:16000], original.pcm[:16000])
    np.testing.assert_array_equal(pcm[48000:], original.pcm[48000:])
    expected = parts.part("rest") - parts.part("drums")
    np.testing.assert_allclose(pcm[17000:47000], expected[17000:47000], atol=.002)


def test_preference_replays_votes_and_changes_proposals(parts):
    for method in ("gp", "grid"):
        for count in range(8):
            pair = preference_round("AB==BBAA"[:count], method)
            assert len(pair) == 2 and pair[0] != pair[1]
            assert np.abs(pair).max() <= 3
        assert len(preference_round("AB==BBAA", method)) == 1
        assert preference_round("=" * 8, method) == [[0, 0]]
    assert preference_round("A") != preference_round("B")
    np.testing.assert_array_equal(preference_edit(parts, 1, 4, 0, 0).pcm, parts.audio.pcm)
    edited = preference_edit(parts, 1, 4, -1.5, 3)
    np.testing.assert_array_equal(edited.pcm[:16000], parts.audio.pcm[:16000])
    assert not np.array_equal(edited.pcm, parts.audio.pcm)


def test_midi_hits_use_own_samples_and_require_matched_tempo(parts, tmp_path):
    mido = pytest.importorskip("mido")
    pattern = tmp_path / "drums.mid"
    sample = tmp_path / "hit.wav"
    audio = parts.audio
    hit = _beat(audio.rate, 70)
    sample.write_bytes(Audio(hit[:, None], audio.rate).wav())
    sequence = mido.MidiFile()
    track = mido.MidiTrack([mido.MetaMessage("set_tempo", tempo=500000)])
    sequence.tracks.append(track)
    for index in range(4):
        track.append(mido.Message("note_on", note=36, velocity=127,
                                  time=sequence.ticks_per_beat if index else 0))
    sequence.save(pattern)
    loop = midi_drums(pattern, {36: sample}, audio, 120, 1)
    np.testing.assert_array_equal(loop.pcm[:, 0], np.tile(hit, 4))
    with pytest.raises(ValueError, match="BPM"):
        midi_drums(pattern, {36: sample}, audio, 100, 1)
