import json
from pathlib import Path
import zipfile

import pytest

from music_popularity.__main__ import main


def test_demo_to_target_free_cli_report(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    main(["fma", "demo"])
    bundle = Path("runs/fma-demo-rf/bundle")
    metadata = json.loads((bundle / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["data_provenance"]["source"] == "synthetic"
    assert metadata["genre_dropout_count"] >= 1
    args = ["fma", "predict", "--bundle", str(bundle), "--audio",
            "data/raw/fma-demo-v1/audio/000/000009.wav", "--genre", "SyntheticA",
            "--methods", "tree-shap", "--output", "runs/inference/example"]
    main(args)
    out = Path("runs/inference/example")
    prediction = json.loads((out / "prediction.json").read_text(encoding="utf-8"))
    assert "actual_log_listens" not in prediction
    assert prediction["data_source"] == "synthetic"
    with zipfile.ZipFile(out / "report.zip") as report:
        explanation = json.loads(report.read("explanations/manifest.json"))["methods"]["tree-shap"]
        assert explanation["status"] == "completed"
        assert explanation["output_value"] == pytest.approx(prediction["predicted_log_listens"])
        assert explanation["converged"]
        assert "figures/tree-shap.png" in report.namelist()
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1


def test_training_requires_completed_extraction(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        main(["fma", "train", "--config", "missing.toml", "--dataset", "incomplete", "--run", "model"])
    assert error.value.code == 1
