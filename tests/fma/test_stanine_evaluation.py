import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.common import file_hash, load_json, write_json


study = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "fma_stanine_evaluate.py"))


def test_grade9_and_top_decile_are_distinct():
    truth = pd.DataFrame({"grade": [9, 9, 7, 5, 1], "listens": [15000, 9300, 3000, 1030, 250]},
                         index=[10, 20, 30, 40, 50])
    result = study["grade_metrics"](truth, [8, 9, 9, 5, 1], [3, 3, 1, 0, -1])
    assert result["grade_mae"] == pytest.approx(0.6)
    assert result["grade9_recall"] == result["grade9_precision"] == 0.5
    assert result["top_decile_recall"] == 1  # Equal scores use the smaller track ID first.
    assert result["confusion_matrix"][8][7:] == [1, 1]
    assert study["grade_metrics"](truth, [5] * 5, np.zeros(5))["grade9_precision"] is None


def test_validation_selection_prioritizes_mae_then_macro_f1_then_audio():
    choose = study["choose_variant"]
    means = {"audio": {"grade_mae": 1.4, "macro_f1": .1}, "neighbors": {"grade_mae": 1.5, "macro_f1": .2}}
    assert choose(means) == "audio"
    means["neighbors"]["grade_mae"] = 1.4
    assert choose(means) == "neighbors"
    means["audio"]["macro_f1"] = .2
    assert choose(means) == "audio"


def test_selection_precedes_test_and_is_bound_to_the_selected_weights(tmp_path):
    manifest = tmp_path / "manifest.parquet"
    data = pd.DataFrame({"track_id": [1, 2, 3, 4], "artist_id": [1, 2, 3, 4],
                         "listens": [10, 100, 10, 100], "split": ["validation"] * 2 + ["test"] * 2})
    data.to_parquet(manifest)
    spec = {"dataset_sha256": file_hash(manifest), "cutoffs": list(range(20, 100, 10))}
    write_json(tmp_path / "label-spec.json", spec)
    archive = tmp_path / "archive"
    for seed in study["SEEDS"]:
        for variant in study["VARIANTS"]:
            run = tmp_path / f"s{seed}-{variant}"
            write_json(run / "config.json", {**spec, "seed": seed, "variant": variant})
            (run / "model.pt").write_bytes(b"weights")
            for split in ("validation", "test"):
                frame = data.loc[data.split == split].copy()
                frame["grade"] = [1, 9]
                frame["predicted_grade"] = frame.grade if variant == "audio" else 5
                frame["score"] = [0., 1.]
                frame.to_csv(run / f"predictions-{split}.csv", index=False)
                if variant == "audio":
                    baseline = archive / run.name
                    baseline.mkdir(parents=True, exist_ok=True)
                    frame.assign(predicted_count=frame.listens).to_csv(baseline / f"predictions-{split}.csv", index=False)
    evaluate = study["evaluate"]
    with pytest.raises(ValueError, match="validation selection"):
        evaluate("test", tmp_path, manifest, archive)
    selection = load_json(evaluate("select", tmp_path, manifest, archive))
    assert selection["run"] == "s42-audio"
    assert load_json(evaluate("test", tmp_path, manifest, archive))["test"]["seed_mean"]["audio"]["grade_mae"] == 0
    (tmp_path / "s42-audio/model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Published selection differs"):
        evaluate("test", tmp_path, manifest, archive)
