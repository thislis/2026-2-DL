from types import SimpleNamespace

import numpy as np
from streamlit.testing.v1 import AppTest


def test_missing_stanine_bundle_explains_setup(tmp_path):
    app = AppTest.from_string(
        f"from music_popularity.fma.gui.stanine_app import main\nmain({str(tmp_path)!r})"
    ).run(timeout=20)
    assert not app.exception
    assert "등급 예측 모델을 찾을 수 없습니다" in app.info[0].value
    assert not app.get("audio")


def test_upload_ordinal_grade_evidence_and_clear(tmp_path, monkeypatch):
    from music_popularity.fma import stanine_inference as service
    from music_popularity.fma.gui import stanine_app

    (tmp_path / "bundle.json").write_text("{}", encoding="utf-8")
    bundle = SimpleNamespace(genre_vocab={"UNK": 0, "Rock": 1}, config={"variant": "neighbors"},
                             model_id="fixture", preprocess={}, stats={
                                 "mel_mean": np.zeros(128), "mel_std": np.ones(128)})
    clip = SimpleNamespace(waveform=np.zeros(2048), valid_samples=2048, sample_rate=22050,
                           segment_start_sec=2.0, mel=np.zeros((1, 128, 4)),
                           valid_frame_mask=np.ones(4, dtype=bool))
    counts, methods = [], []
    monkeypatch.setattr(stanine_app, "_load_bundle", lambda *args: bundle)
    monkeypatch.setattr(service, "prepare_clip", lambda *args, **kwargs: clip)

    def predict(bundle, clip, artist_id=None):
        counts.append(artist_id)
        return {"predicted_grade": 9, "grade_count_min": 9272, "grade_count_max": None,
                "expected_grade": 8.8, "probabilities": [.01] * 8 + [.92],
                "neighbors": {"n_neighbors": 50, "fallback": False, "trimmed_mean": 1250}}

    def explain(bundle, clip, requested, artist_id=None):
        name, = requested
        methods.append(name)
        result = ({"values": np.array([.3, -.15]), "base_value": 4., "feature_names": ["MFCC", "genre"]}
                  if name == "group-shap" else {"values": np.ones((128, 4))})
        return {"target": "expected_grade", "methods": {name: {"status": "completed", **result}}}

    monkeypatch.setattr(service, "predict_clip", predict)
    monkeypatch.setattr(service, "explain_clip", explain)
    app = AppTest.from_string(
        f"from music_popularity.fma.gui.stanine_app import main\nmain({str(tmp_path)!r})"
    ).run(timeout=20)
    app.file_uploader[0].upload("track.mp3", b"music").run(timeout=20)
    assert not app.exception
    assert "9,272회 이상" in app.get("html")[0].proto.body
    assert counts == [None] and methods == ["gradcam"]
    assert len(app.get("audio")) == 2
    app.radio(key="stanine_method").set_value("group-shap").run(timeout=20)
    assert not app.exception
    assert counts == [None] and methods == ["gradcam", "group-shap"]
    app.radio(key="stanine_method").set_value("gradcam").run(timeout=20)
    assert len(methods) == 2
    regression_inputs = []
    monkeypatch.setattr(stanine_app.count_app, "_bundle", lambda *args: bundle)

    def capture_count_input(bundle, settings, source, source_hash, start, genre, truth, title):
        regression_inputs.append((source, start, genre, title))

    monkeypatch.setattr(stanine_app.count_app, "render_count_analysis", capture_count_input)
    app.radio(key="prediction_target").set_value("count").run(timeout=20)
    assert not app.exception and regression_inputs == [(b"music", None, "unknown", "track")]
    assert not app.get("html")
    app.radio(key="prediction_target").set_value("grade").run(timeout=20)
    assert not app.exception and "9,272회 이상" in app.get("html")[0].proto.body
    app.file_uploader[0].clear().run(timeout=20)
    assert not app.exception and not app.get("audio")
    assert "stanine_analysis" not in app.session_state
