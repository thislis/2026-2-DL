"""Run real native edits, substituting only model inference and optional generation."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from music_popularity.fma import stanine_inference
from music_popularity.fma.contracts import PreparedClip
from music_popularity.fma.editing import genre_scores as scores, transfer
from music_popularity.fma.editing.compare import pcm_hash
from music_popularity.fma.editing.render import Effect, apply_effect
from music_popularity.fma.editing.source import Audio, read_audio
from music_popularity.fma.editing.stems import Stems
from music_popularity.fma.editing.transfer import Transfer, transform


def _checkpoint(*_):
    pass


def _clip(genre, gid, token):
    return PreparedClip(
        waveform=np.zeros(4), sample_rate=1024, source_hash="file", clip_hash=token,
        segment_start_sec=0., valid_samples=3, mel=np.zeros((2, 4)), baseline_mel=np.zeros((2, 4)),
        x_num=np.zeros(148), x_raw=np.zeros(148), genre_id=gid, genre=genre,
        valid_frame_mask=np.array([True, True, True, False]), qa={"genre_unknown": not gid},
    )


@pytest.fixture
def bundle(monkeypatch):
    model = SimpleNamespace(
        kind="fusion", model_id="test", model_hash="weights", device="cpu", config={},
        preprocess={"hop_length": 512}, manifest={"files": {"preprocess.json": "preprocess"}},
        genre_vocab={"UNK": 0, "Folk": 1, "Electronic": 2, "Jazz": 3}, prepared=[], calls=[],
    )

    def prepare(wav, bundle, *, segment_start, genre):
        assert segment_start == 0.
        token = pcm_hash(read_audio(wav))
        bundle.prepared.append(token)
        return _clip(genre, bundle.genre_vocab.get(genre, 0), token)

    def predict(bundle, clip):
        assert clip.genre_id == bundle.genre_vocab.get(clip.genre, 0)
        assert clip.qa["genre_unknown"] == (clip.genre == "unknown")
        bundle.calls.append((clip.clip_hash, clip.genre))
        original = not bundle.prepared or clip.clip_hash == bundle.prepared[0]
        label = clip.genre == "Electronic"
        value = ((4., 5.) if original else (3., 2.75))[label]
        field = "expected_grade" if bundle.kind == "stanine" else "predicted_log_listens"
        return {field: value, "genre": clip.genre, "genre_id": clip.genre_id, "clip_hash": clip.clip_hash}

    monkeypatch.setattr(scores.service, "prepare_clip", prepare)
    monkeypatch.setattr(scores.service, "predict_clip", predict)
    monkeypatch.setattr(stanine_inference, "predict_clip", predict)
    return model


@pytest.fixture(scope="module")
def stems():
    rate = 22050
    t = np.arange(29 * rate)[:, None] / rate
    rng = np.random.default_rng(42)
    parts = {
        "vocals": .07 * np.sin(2 * np.pi * 440 * t),
        "drums": .12 * rng.normal(size=t.shape) * np.exp(-16 * (t % .5)),
        "bass": .08 * np.sin(2 * np.pi * 110 * t),
        "other": .03 * np.sin(2 * np.pi * 1500 * t) + .015 * np.sin(2 * np.pi * 5500 * t),
    }
    parts = {name: samples.astype(np.float32) for name, samples in parts.items()}
    return Stems(Audio(sum(parts.values()), rate, 3 * rate), parts, "uploaded", {"use_stem_sum": False})


def test_preview_only_scores_requested_label_and_never_mutates_original(bundle):
    clip = _clip("unknown", 0, "unchanged")
    original = {"genre": "unknown", "genre_id": 0, "predicted_log_listens": 4.}
    for target in (None, "unknown"):
        assert scores.preview(bundle, clip, original, target) == [original]
    assert bundle.calls == []
    rows = scores.preview(bundle, clip, original, "Electronic")
    assert [item["predicted_log_listens"] for item in rows] == [4., 5.]
    assert bundle.calls == [("unchanged", "Electronic")]
    assert (clip.genre, clip.genre_id, clip.qa) == ("unknown", 0, {"genre_unknown": True})
    assert not bundle.prepared
    with pytest.raises(ValueError, match="장르"):
        scores.preview(bundle, clip, original, "Unregistered")


@pytest.mark.parametrize("kind,field", [("fusion", "predicted_log_listens"), ("stanine", "expected_grade")])
def test_native_transform_uses_two_waveforms_and_two_selected_labels(stems, bundle, kind, field):
    bundle.kind = kind
    audio = stems.audio
    before = audio.pcm.copy()
    spec = Transfer("genre", "mix", target="Electronic", protect=("vocals", "chords"))
    result = transform(audio, spec, bundle, "unknown", stems=stems)
    report = result.report
    json.dumps(report, allow_nan=False)
    assert np.array_equal(audio.pcm, before)
    assert report["start_frame"] == audio.start_frame
    assert report["vocals"]["excluded_from_edit"] and not report["vocals"]["estimated"]
    # Independently reconstruct the dry voice plus only the adjusted accompaniment.
    backing = audio.with_pcm(stems.part("backing"))
    for params in report["applied"]["eq"]:
        backing = apply_effect(backing, Effect(**params), 0., audio.duration)
    np.testing.assert_allclose(result.converted.pcm, backing.pcm + stems.part("vocals"), atol=1.e-7)
    assert report["matched_pcm"] == bundle.prepared
    assert len(set(bundle.prepared)) == 2
    assert bundle.calls == [(digest, label) for digest in bundle.prepared
                            for label in ("unknown", "Electronic")]
    assert [clip.genre for clip in result.clips] == ["unknown", "unknown"]
    table = report["scores"]
    assert table["output"] == field
    assert [row["genre"] for row in table["rows"]] == ["unknown", "Electronic"]
    assert table["effects"] == dict(audio=-1., label=1., audio_at_target=-2.25,
                                    interaction=-1.25, label_after=-.25, total=-1.25)
    assert all(level["peak_dbtp"] <= -1 for level in report["levels"])
    assert abs(report["levels"][0]["lufs"] - report["levels"][1]["lufs"]) <= .2


def test_same_genre_text_arrangement_reuses_one_label(stems, bundle):
    spec = Transfer("text", "arrange", target="Jazz", prompt="재즈 피아노와 로파이 힙합",
                    parts=("drums",), protect=("vocals",), bpm=120, downbeat=0.)
    output = transform(stems.audio, spec, bundle, "Jazz", stems=stems)
    details = output.report["applied"]
    assert set(details["styles"]) == {"Jazz", "Hip-Hop"}
    assert all(row["parts"]["drums"]["change_rms"] > 0 for row in details["arrangements"])
    assert [row[1] for row in bundle.calls] == ["Jazz", "Jazz"]
    assert output.report["scores"]["effects"] == {"audio": -1.}


def test_reference_without_target_only_scores_original_genre(stems, bundle):
    audio = stems.audio
    reference = apply_effect(audio, Effect("bell", 3., 110.), 0., audio.duration)
    spec = Transfer("reference", "mix")
    result = transform(audio, spec, bundle, "Folk", reference=reference)
    assert result.report["reference"]["pcm"] == pcm_hash(reference)
    assert result.report["applied"]["eq"]
    assert [genre for _, genre in bundle.calls] == ["Folk", "Folk"]
    assert result.report["scores"]["effects"] == {"audio": -1.}


def test_cover_with_locked_vocals_never_submits_voice(stems, bundle, monkeypatch):
    spec = Transfer("text", "cover", prompt="Jazz", protect=("vocals", "bpm"), bpm=120)

    def generate(audio, **kwargs):
        assert np.array_equal(audio.pcm, stems.part("backing"))
        assert kwargs["instrumental"] and kwargs["bpm"] == 120
        return audio.with_pcm(audio.pcm * .75), {"engine": "test"}

    monkeypatch.setattr(transfer.cover, "generate", generate)
    out = transform(stems.audio, spec, bundle, "unknown", stems=stems)
    middle = slice(stems.audio.rate, 2 * stems.audio.rate)
    expected = stems.part("vocals") + .75 * stems.part("backing")
    np.testing.assert_allclose(out.converted.pcm[middle], expected[middle], atol=1.e-7)
    assert out.report["scores"]["effects"] == {"audio": -1.}


def test_invalid_targets_and_unmet_protection_stop_before_scoring(stems, bundle):
    spec = Transfer("genre", "mix", "Folk")
    for bad in (replace(spec, target=None), replace(spec, style="House"),
                replace(spec, strength=0), replace(spec, parts=("vocals",)),
                replace(spec, protect=("vocals",)), replace(spec, bpm=301),
                Transfer("reference", "mix"), Transfer("text", "mix", prompt="   "),
                Transfer("text", "mix", prompt="bright", target="Other")):
        with pytest.raises(ValueError):
            transform(stems.audio, bad, bundle, "unknown")
    shifted = replace(stems, audio=replace(stems.audio, start_frame=99))
    with pytest.raises(ValueError, match="분석 위치"):
        transform(stems.audio, replace(spec, protect=("vocals",)), bundle, "unknown", stems=shifted)
    assert not bundle.calls and not bundle.prepared


def test_mismatched_masks_and_neighbor_models_are_rejected(bundle, stems, monkeypatch):
    clips = [_clip("Folk", 1, "a"), _clip("Folk", 1, "b")]
    clips[1].valid_frame_mask[0] = False
    monkeypatch.setattr(scores.service, "prepare_clip", lambda *a, **kw: clips.pop(0))
    with pytest.raises(ValueError, match="프레임"):
        scores.score_pair(bundle, [stems.audio] * 2, "Folk", None, _checkpoint)
    bundle.config["variant"] = "neighbors"
    with pytest.raises(ValueError, match="유사곡"):
        scores.preview(bundle, _clip("Folk", 1, "a"), {}, "Jazz")


def test_explanations_ignore_padding_and_preserve_signed_shap(bundle, monkeypatch):
    clips = [_clip("unknown", 0, key) for key in ("a", "b")]

    def explain(_model, clip, methods):
        assert clip.genre == "unknown"
        method, = methods
        result = {"status": "completed"}
        if method == "group-shap":
            result.update(values=np.array([-.3, .2]), group_names=["brightness", "genre"], converged=True)
        else:
            result["values"] = np.array([[1., -1., 2., 500.]])
        return {"methods": {method: result}}

    monkeypatch.setattr(scores.service, "explain_clip", explain)
    for method, expected in [("group-shap", [-.3, .2]), ("gradcam", [1/3, 2/3]), ("ig", [.5, .5])]:
        result = scores.explain_pair(bundle, clips, method, _checkpoint)
        for slot in ("original", "converted"):
            assert result[slot]["values"] == pytest.approx(expected)


def test_transfer_gui_generates_only_on_click_and_clears_old_downloads(stems, bundle, monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest
    from music_popularity.fma.gui import editor

    bundle.methods = []
    path = tmp_path / "upload.wav"
    path.write_bytes(stems.audio.wav())
    monkeypatch.setattr(editor, "_bundle_fixture", bundle, raising=False)
    monkeypatch.setattr(editor, "_clip_fixture", _clip("unknown", 0, "original"), raising=False)
    monkeypatch.setattr(transfer.cover, "available", lambda: False)
    app = AppTest.from_string(f"""
import streamlit as st
from music_popularity.fma.gui import editor
from music_popularity.fma.gui.app import _reset_for_input, _collect_job
_reset_for_input(st.radio('input', ['song', 'new'], key='input'))
_collect_job()
original = dict(genre='unknown', predicted_log_listens=4., predicted_listens_inverse=54.)
editor.panel(editor._bundle_fixture, {str(path)!r}, editor._clip_fixture, None, prediction=original)
""", default_timeout=25).run()
    app.radio(key="edit_workspace").set_value("transfer").run()
    assert not bundle.calls and not app.exception
    app.selectbox(key="edit_target_genre_genre").set_value("Electronic").run()
    assert bundle.calls == [("original", "Electronic")]
    app.radio(key="edit_transfer_engine_genre_mix_arrange").set_value("mix").run()
    assert not app.exception and not bundle.prepared
    app.button(key="edit_transfer_run").click().run()
    if "job" in app.session_state:
        app.session_state["job"].future.result(timeout=25)
        app.run()
    assert not app.error and not app.exception
    report = app.session_state["edit_report"]
    assert len(report["scores"]["rows"]) == 2 and len(bundle.prepared) == 2
    assert len(app.get("download_button")) == 4
    next(r for r in app.radio if r.label == "어떤 음원이 더 마음에 드시나요?").set_value("변환곡").run()
    assert app.session_state["edit_report"]["selection"] == "변환곡"
    assert len(bundle.calls) == 5
    app.slider(key="edit_transfer_strength").set_value(40).run()
    assert not app.get("download_button") and "edit_report" not in app.session_state
    app.radio(key="input").set_value("new").run()
    assert not app.exception and "transfer" not in app.session_state["editor"]


def test_report_contains_full_comparison_but_no_audio_or_active_markup(stems, bundle):
    import io
    from zipfile import ZipFile
    from music_popularity.fma.inference.export import export_report

    spec = Transfer("text", "mix", target="Electronic", prompt="warm <script>test()</script>")
    result = transform(stems.audio, spec, bundle, "unknown")
    with ZipFile(io.BytesIO(export_report({}, comparison=result.report))) as z:
        assert json.loads(z.read("edits/comparison.json")) == result.report
        html = z.read("report.html").decode("utf-8")
        assert "<script>" not in html and "장르 변환" in html and "Electronic" in html
        assert not any(name.endswith(".wav") for name in z.namelist())


def test_stemfx_uses_same_instrument_and_leaves_other_parts_untouched(stems, bundle, monkeypatch):
    spec = Transfer("reference", "stemfx", parts=("drums",), strength=.5, protect=("vocals",))
    monkeypatch.setattr(transfer.workers, "style", lambda *args: Effect("gain", -2))
    result = transform(stems.audio, spec, bundle, "unknown", stems=stems, reference=stems.audio,
                       ref_stems=stems)
    expected = apply_effect(stems.audio, Effect("gain", -1), 0., stems.audio.duration, stems.part("drums"))
    assert np.array_equal(result.converted.pcm, expected.pcm)
    assert result.report["applied"]["method"] == "StemFX 제한 적용"
    assert result.report["vocals"]["excluded_from_edit"]
