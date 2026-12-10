import io
import json
from pathlib import Path
import shutil
from types import SimpleNamespace
import zipfile

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor

from music_popularity.fma.inference.bundle import export_bundle, file_hash, load_bundle, validate_bundle, write_json
from music_popularity.fma.inference.export import export_report
from music_popularity.fma.inference.service import explanation_key, predict_clip
from music_popularity.fma.models.trees import tree_input


@pytest.fixture
def completed_run(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "xai").mkdir()
    rng = np.random.default_rng(9)
    numeric = rng.normal(size=(20, 148)).astype(np.float32)
    genres = np.arange(20) % 2
    model = RandomForestRegressor(n_estimators=5, max_depth=3, random_state=1)
    matrix = tree_input(numeric, genres, 2)
    model.fit(matrix, numeric[:, 0] + 3)
    joblib.dump(model, run / "model.joblib")
    write_json(run / "model_config.json", {"kind": "rf", "n_genres": 2, "include_genre": True})
    write_json(run / "metadata.json", {"dataset": "absent", "data_provenance": {"source": "synthetic"}})
    from music_popularity.fma.preprocessing.schema import feature_schema, settings
    preprocess = settings()
    schema = feature_schema(preprocess)
    preprocess.update(schema_version=1, feature_hash=schema["hash"])
    write_json(run / "preprocess.json", preprocess)
    write_json(run / "feature_schema.json", schema)
    write_json(run / "genre_vocab.json", {"UNK": 0, "Rock": 1})
    np.savez(run / "stats.npz", numeric_median=np.zeros(148), numeric_mean=np.zeros(148),
             numeric_std=np.ones(148), mel_mean=np.zeros(128), mel_std=np.ones(128))
    np.savez(run / "xai/background.npz", x_num=numeric[:5], genre_id=genres[:5])
    np.savez(run / "smoke_input.npz", x_num=numeric[0], genre_id=genres[0],
             mel=np.zeros((1, 128, 16), np.float32), valid_frame_mask=np.ones(16, bool))
    write_json(run / "smoke_expected.json", {"predicted_log_listens": model.predict(matrix[:1])[0]})
    return run


def test_bundle_runs_without_training_data_and_detects_corruption(completed_run, tmp_path):
    output = tmp_path / "portable"
    export_bundle(completed_run, output)
    assert validate_bundle(output)["status"] == "passed"
    # The original run and all datasets are unavailable at inference time.
    shutil.rmtree(completed_run)
    assert validate_bundle(output)["status"] == "passed"
    with (output / "stats.npz").open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(output)


def test_bundle_rejects_path_escape_before_loading(completed_run, tmp_path):
    output = tmp_path / "portable"
    export_bundle(completed_run, output)
    manifest = json.loads((output / "bundle.json").read_text())
    manifest["files"]["../outside.joblib"] = "0" * 64
    write_json(output / "bundle.json", manifest)
    with pytest.raises(ValueError, match="경로"):
        load_bundle(output)


@pytest.mark.parametrize("change", ["order", "unk"])
def test_schema_order_and_unknown_id_checked_even_with_updated_checksums(completed_run, tmp_path, change):
    output = tmp_path / "portable"
    export_bundle(completed_run, output)
    manifest = json.loads((output / "bundle.json").read_text())
    if change == "order":
        name = "feature_schema.json"
        schema = json.loads((output / name).read_text())
        schema["names"][0], schema["names"][1] = schema["names"][1], schema["names"][0]
        write_json(output / name, schema)
    else:
        name = "genre_vocab.json"
        write_json(output / name, {"Rock": 0, "UNK": 1})
    manifest["files"][name] = file_hash(output / name)
    write_json(output / "bundle.json", manifest)
    with pytest.raises(ValueError, match="schema|vocabulary"):
        load_bundle(output)


def test_cache_keys_and_report_are_tied_to_input(completed_run, tmp_path):
    output = tmp_path / "portable"
    export_bundle(completed_run, output)
    bundle = load_bundle(output)
    with np.load(output / "smoke_input.npz") as data:
        clip = SimpleNamespace(**{key: data[key] for key in data.files})
    clip.source_hash = clip.clip_hash = "clip-a"
    clip.segment_start_sec = 0.0
    clip.valid_samples = 661500
    clip.genre = "unknown"
    clip.qa = {}
    prediction = predict_clip(bundle, clip)
    assert prediction["data_source"] == "synthetic"
    assert "actual_log_listens" not in prediction
    first = explanation_key(bundle, clip, ["tree-shap"])
    clip.genre_id = 1
    assert first != explanation_key(bundle, clip, ["tree-shap"])
    clip.genre_id = 0
    assert first != explanation_key(bundle, clip, ["tree-shap"], {"seed": 8})
    explanations = {"methods": {"tree-shap": {"status": "completed", "values": np.array([.1, -.2]),
                                             "feature_names": ["one", "two"], "delta": 0.0},
                                 "ig": {"status": "failed", "error": "test failure <tag>"}}}
    data = export_report(prediction, explanations)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert "figures/tree-shap.png" in archive.namelist()
        assert "explanations/arrays.npz" in archive.namelist()
        assert "&lt;tag&gt;" in archive.read("report.html").decode()
        assert json.loads(archive.read("prediction.json"))["model_id"] == bundle.model_id
        with np.load(io.BytesIO(archive.read("explanations/arrays.npz"))) as arrays:
            np.testing.assert_allclose(arrays["tree-shap_values"], [.1, -.2])


def test_loaded_gui_renders_real_bundle_prediction(completed_run, tmp_path):
    from streamlit.testing.v1 import AppTest
    output = tmp_path / "portable"
    export_bundle(completed_run, output)
    config = tmp_path / "gui.toml"
    config.write_text("bundles = [" + json.dumps(str(output)) + "]\ndevice='cpu'\n", encoding="utf-8")
    # AppTest cannot upload files. Inject only the source selector and use the
    # real bundle, prediction service, result views, charts and report exporter.
    script = '''
import hashlib
import json
import streamlit as st
import numpy as np
from types import SimpleNamespace
from music_popularity.fma.gui import app
from music_popularity.fma.inference.bundle import load_bundle
from music_popularity.fma.inference.service import predict_clip
bundle = load_bundle(BUNDLE_PATH)
with np.load(bundle.path / "smoke_input.npz") as data:
    clip = SimpleNamespace(**{key: data[key] for key in data.files})
clip.source_hash = clip.clip_hash = "fixture"
clip.segment_start_sec, clip.valid_samples, clip.sample_rate = 0., 661500, 22050
clip.waveform, clip.genre, clip.qa = np.zeros(661500), "unknown", {}
app._audio_source = lambda settings: (b"test", "fixture", 0., None, None, "fixture track")
app._reset_for_input = lambda key: st.session_state.update(input_key=key)
import hashlib
request_key = hashlib.sha256(json.dumps([bundle.manifest, "fixture", 0., "unknown", "cpu"], sort_keys=True).encode()).hexdigest()
st.session_state["input_key"] = request_key  # mark the injected input as already analysed
st.session_state["clip"] = clip
st.session_state["prediction"] = predict_clip(bundle, clip)
app.main(CONFIG_PATH)
'''.replace("BUNDLE_PATH", repr(str(output))).replace("CONFIG_PATH", repr(str(config)))
    app = AppTest.from_string(script).run(timeout=20)
    assert not app.exception
    assert any("예상 재생 수" in element.value for element in app.html)
    assert "합성 음원" in app.warning[0].value
    assert any(button.label == "보고서 만들기" for button in app.button)
