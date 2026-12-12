from dataclasses import replace
import io
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from music_popularity.fma.editing import compare as editing
from music_popularity.fma.editing import propose, workers
from music_popularity.fma.editing.render import Effect
from music_popularity.fma.editing.replay import replay
from music_popularity.fma.editing.source import Audio, read_audio
from music_popularity.fma.editing.stems import FOUR_PARTS, Stems, uploaded_stems
from music_popularity.fma.inference.export import export_report


@pytest.fixture
def tracks():
    rate = 22050
    rng = np.random.default_rng(14)
    t = np.arange(29 * rate)[:, None] / rate
    noise = rng.normal(0, .008, size=(len(t), 2))
    vocal = Audio(.1 * np.sin(2 * np.pi * 1700 * t) + noise, rate)
    backing = Audio(.08 * np.sin(2 * np.pi * 1700 * t) + .18 * np.sin(2 * np.pi * 320 * t) - noise, rate)
    return Audio(vocal.pcm + backing.pcm, rate), vocal, backing


@pytest.fixture
def bundle(monkeypatch):
    def prepare(data, bundle, segment_start, genre):
        assert segment_start == 0
        audio = read_audio(data)
        return SimpleNamespace(valid_samples=len(audio.pcm), valid_frame_mask=np.array([1, 1, 0]),
                               genre_id=1 if genre == "Pop" else 0, audio=audio)

    def predict(bundle, clip):
        return dict(predicted_log_listens=float(clip.audio.pcm.std()), genre_id=clip.genre_id)

    monkeypatch.setattr(editing.service, "prepare_clip", prepare)
    monkeypatch.setattr(editing.service, "predict_clip", predict)
    return SimpleNamespace(config={}, kind="fusion", device="cpu", model_hash="m", model_id="test",
                           manifest={"files": {"preprocess.json": "p"}})


def test_backing_edits_preserve_vocals_and_replay_exactly(tracks, bundle):
    mix, vocal, backing = tracks
    files = {"vocals": vocal.wav(), "backing": backing.wav()}
    stems = uploaded_stems(mix, files)
    request = editing.Request("vocal", 3, 9, "backing", protect_vocals=True)
    result = editing.compare(mix, request, bundle, "Pop", stems=stems)
    assert len(result.tracks) == 3
    assert result.record["variants"][1]["after"] < result.record["variants"][1]["before"]
    middle = 5 * mix.rate
    np.testing.assert_allclose(result.raw[1].pcm[middle] - backing.pcm[middle] * 10 ** (-1.5 / 20),
                               vocal.pcm[middle], atol=2e-7)
    assert np.array_equal(result.raw[1].pcm[:mix.rate * 3], mix.pcm[:mix.rate * 3])
    assert np.array_equal(result.raw[2].pcm[mix.rate * 9:], mix.pcm[mix.rate * 9:])
    report = json.loads(json.dumps(result.report("A안"), allow_nan=False))
    raw, matched = replay(mix.wav(), report, files=files)
    assert np.array_equal(raw[1].pcm, result.raw[1].pcm)
    assert np.array_equal(matched[2].pcm, result.tracks[2].pcm)
    assert [p["genre_id"] for p in report["predictions"]] == [1, 1, 1]
    with ZipFile(io.BytesIO(export_report({"target": "stanine_grade"}, comparison=report))) as archive:
        assert json.loads(archive.read("edits/comparison.json"))["selection"] == "A안"
        assert not any(name.endswith(".wav") for name in archive.namelist())
    with pytest.raises(ValueError, match="원곡"):
        replay(backing.wav(), report, files=files)
    report["variants"][0]["effect"]["gain_db"] = -2
    with pytest.raises(ValueError, match="재현"):
        replay(mix.wav(), report, files=files)


def test_mismatched_or_misaligned_stems(tracks):
    mix, voice, other = tracks
    with pytest.raises(ValueError, match="채널"):
        uploaded_stems(mix, {"drums": voice.wav(), "rest": Audio(other.pcm[:, :1], mix.rate).wav()})
    with pytest.raises(ValueError, match="중복"):
        uploaded_stems(mix, {"vocals": voice.wav(), "backing": voice.wav()})
    exports = {"vocals": voice.wav(), "backing": other.wav()}
    stems = uploaded_stems(mix.with_pcm(mix.pcm * .8), exports)
    assert stems.diagnostics["use_stem_sum"] and stems.diagnostics["lag_samples"] == 0
    assert np.array_equal(stems.audio.pcm, mix.pcm)
    rng = np.random.default_rng(5)
    drum = mix.with_pcm(rng.normal(0, .15, size=mix.pcm.shape))
    shifted = drum.with_pcm(np.roll(drum.pcm + voice.pcm, 40, axis=0))
    with pytest.raises(ValueError, match="정렬"):
        uploaded_stems(shifted, {"drums": drum.wav(), "rest": voice.wav()})


def test_reject_bad_requests_and_estimated_vocal_lock(tracks, bundle):
    mix, voice, backing = tracks
    stems = Stems(mix, {"vocals": voice.pcm, "backing": backing.pcm}, "scnet", {})
    request = editing.Request("balance", 2, 8, "backing", protect_vocals=True)
    with pytest.raises(ValueError, match="보컬 고정"):
        editing.compare(mix, request, bundle, "Pop", stems=stems)
    for invalid in (replace(request, goal="no_goal"), replace(request, start=-1),
                    replace(request, end=32), replace(request, strength=4)):
        with pytest.raises(ValueError):
            editing.compare(mix, invalid, bundle, "Pop", stems=stems)
    bundle.config["variant"] = "neighbors"
    with pytest.raises(ValueError, match="유사곡"):
        editing.paired_predictions(bundle, "Pop", [mix])


def test_band_settings_and_cache_do_not_cross_genres(tracks, bundle):
    mix = tracks[0]
    observation = propose.manual_observation(mix, 2, 10, "low_mid")
    request = editing.Request("low_mid", 2, 10, observation=observation)
    cache = {}
    result = editing.compare(mix, request, bundle, "Pop", cache=cache)
    assert len(result.tracks) == len(cache) == 3
    rows = editing.paired_predictions(bundle, "unknown", result.tracks, cache=cache)
    assert len(cache) == 6 and rows[0]["genre_id"] == 0
    assert len(replay(mix.wav(), result.report())[0]) == 3
    with pytest.raises(ValueError, match="구간"):
        editing.compare(mix, replace(request, end=25), bundle, "Pop")
    longer = Audio(np.concatenate((mix.pcm, mix.pcm[:1])), mix.rate)
    with pytest.raises(ValueError, match="유효 프레임"):
        editing.paired_predictions(bundle, "Pop", [mix, longer])


def test_reference_parts_use_same_instrument_and_fallback(tracks, bundle, monkeypatch):
    mix, voice, backing = tracks
    parts = dict(zip(FOUR_PARTS, [voice.pcm, backing.pcm * .6, backing.pcm * .3, backing.pcm * .1]))
    stems = Stems(mix, parts, "uploaded", {"use_stem_sum": False})
    ref = Audio(mix.pcm[:mix.rate * 10], mix.rate)
    uploads = {name: mix.with_pcm(pcm).wav() for name, pcm in parts.items()}
    ref_parts = uploaded_stems(ref, uploads)
    assert ref_parts.part("drums").shape == ref.pcm.shape
    request = editing.Request("reference", 3, 13, "drums", use_model=True)
    monkeypatch.setattr(workers, "version", lambda name: "synthetic")

    def unavailable(*args):
        raise RuntimeError("offline")

    monkeypatch.setattr(workers, "style", unavailable)
    monkeypatch.setattr(propose, "reference_effect", lambda *args: Effect("bell", 1, 300))
    distances = iter([2., 1.])
    monkeypatch.setattr(propose, "reference_distance", lambda *args: next(distances))
    result = editing.compare(mix, request, bundle, "Pop", stems=stems, reference=ref,
                             reference_stems=ref_parts)
    assert len(result.tracks) == 2 and "offline" in result.record["notes"][0]
    assert result.record["variants"][0]["label"] == "대역 맞춤"
    monkeypatch.setattr(propose, "reference_effect", lambda *args: None)
    held = editing.compare(mix, replace(request, use_model=False), bundle, "Pop", stems=stems,
                           reference=ref, reference_stems=ref_parts)
    assert not held.tracks and held.record["decision"] == "keep_original"


def test_gui_changes_drop_old_downloads_and_stale_results(tracks, bundle, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from music_popularity.fma.gui import editor

    path = tmp_path / "song.wav"
    path.write_bytes(tracks[0].wav())
    monkeypatch.setattr(editor, "_test_bundle", bundle, raising=False)
    app = AppTest.from_string(f"""
from types import SimpleNamespace
import streamlit as st
from music_popularity.fma.gui import editor
from music_popularity.fma.gui.app import _reset_for_input, _collect_job
_reset_for_input(st.radio('input', ['song', 'new'], key='source'))
_collect_job()
clip = SimpleNamespace(segment_start_sec=0, genre='Pop', source_hash='test')
editor.panel(editor._test_bundle, {str(path)!r}, clip, None)
""", default_timeout=25).run()
    app.radio(key="edit_goal").set_value("low_mid").run()
    app.button(key="edit_compare").click().run()
    if "job" in app.session_state:
        app.session_state["job"].future.result(timeout=25)
        app.run()
    assert not app.exception and "edit_report" in app.session_state
    assert not app.get("download_button")
    pick = next(radio for radio in app.radio if radio.label == "어떤 소리를 남길까요?")
    pick.set_value("A안").run()
    assert app.session_state["edit_report"]["selection"] == "A안"
    assert len(app.get("download_button")) == 3
    app.radio(key="edit_interval_low_mid").set_value("직접 지정").run()
    assert not app.exception and "edit_report" not in app.session_state
    assert not app.get("download_button")
    app.radio(key="source").set_value("new").run()
    assert not app.exception
    assert "comparison" not in app.session_state["editor"]
    assert "scores" not in app.session_state["editor"]
