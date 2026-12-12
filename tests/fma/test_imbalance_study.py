"""Exercise the production study entry point using generated features and a small CNN."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from music_popularity.fma.common import file_hash, load_json, write_json


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("fma_imbalance_study", ROOT / "scripts/fma_imbalance_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def fixture_config(root, *, groups=("A", "B", "C", "D")):
    dataset = root / "synthetic"
    packed = root / "packed"
    dataset.mkdir()
    packed.mkdir()
    rng = np.random.default_rng(5)
    ids = np.arange(101, 161)
    counts = rng.integers(1, 150, len(ids))
    cutoffs = [10, 20, 30, 40, 60, 80, 100, 120]
    frame = pd.DataFrame({"track_id": ids, "split": np.repeat(["training", "validation", "test"], 20),
                          "artist_id": ids, "genre": np.resize(groups, len(ids)), "listens": counts,
                          "log_listens": np.log1p(counts), "stanine_grade": 1 + np.searchsorted(cutoffs, counts, "right")})
    frame.to_parquet(dataset / "manifest.parquet", index=False)
    manifest_hash = file_hash(dataset / "manifest.parquet")
    write_json(dataset / "reference-label-spec.json", {"cutoffs": cutoffs, "equal_at_cutoff": "upper"})
    write_json(dataset / "provenance.json", {"manifest_sha256": manifest_hash, "augmentation": {
        "label_spec_sha256": file_hash(dataset / "reference-label-spec.json")}})
    columns = [f"feature-{i}" for i in range(148)]
    acoustic = pd.DataFrame(rng.normal(size=(len(ids), 148)), index=pd.Index(ids, name="track_id"), columns=columns)
    acoustic.to_parquet(dataset / "acoustic.parquet")
    write_json(dataset / "feature_schema.json", {"names": columns})
    write_json(dataset / "genre_vocab.json", {"UNK": 0, **{g: i for i, g in enumerate(groups, 1)}})
    write_json(dataset / "preprocess.json", {"n_mels": 128})
    np.savez(dataset / "stats.npz", numeric_mean=np.zeros(148), numeric_std=np.ones(148),
             numeric_median=np.zeros(148), mel_mean=np.zeros(128), mel_std=np.ones(128))
    files = {name: file_hash(dataset / name) for name in (
        "acoustic.parquet", "feature_schema.json", "genre_vocab.json", "preprocess.json", "stats.npz")}
    write_json(dataset / "features-complete.json", {"rows": len(ids), "files": files})
    write_json(packed / "source.json", {"manifest": manifest_hash, "features": file_hash(dataset / "features-complete.json")})
    np.save(packed / "mels.npy", rng.normal(size=(len(ids), 128, 8)).astype("float16"))
    np.save(packed / "masks.npy", np.ones((len(ids), 8), dtype=bool))
    np.save(packed / "track_ids.npy", ids)
    config = root / "fixture.toml"
    config.write_text(f"""dataset = "{dataset.as_posix()}"
packed_mels = "{packed.as_posix()}"
output = "{(root / 'output').as_posix()}"
seeds = [42]
cohort_seed = 42
[training]
epochs = 1
batch_size = 10
learning_rate = 0.001
encoder_learning_rate = 0.001
genre_dropout = 0.05
weight_decay = 0.0001
gradient_clip = 1.0
[architecture]
channels = [1, 1, 1, 1]
d_token = 4
n_blocks = 1
n_heads = 1
head_dim = 4
dropout = 0.1
include_genre = true
""", encoding="utf-8")
    return config


def test_end_to_end_and_completed_run_reuse(tmp_path, monkeypatch):
    config = fixture_config(tmp_path)
    output = tmp_path / "output"
    args = ["--config", str(config), "--device", "cpu"]
    study.main([*args, "--prepare-only"])
    assert (output / "cohorts/cohorts.json").is_file()
    assert not (output / "seed-42").exists()
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    evaluate = study.evaluate

    def evaluate_after_selection(*arguments):
        assert len(load_json(output / "selection.json")["checkpoints"]) == 16
        return evaluate(*arguments)

    monkeypatch.setattr(study, "evaluate", evaluate_after_selection)
    try:
        study.main(args)
        selected = load_json(output / "selection.json")["checkpoints"]
        assert len(selected) == 16
        stamps = {path: (output / path).stat().st_mtime_ns for path in selected}
        original = pd.read_parquet(tmp_path / "synthetic/manifest.parquet").set_index("track_id")
        for best in selected:
            scores = pd.read_csv((output / best).with_name("predictions.csv"))
            assert set(scores.split) == {"validation", "test"}
            if "listens" in Path(best).parts:
                assert {"predicted_listens", "predicted_log_listens"} <= set(scores.columns)
                assert scores.predicted_listens.ge(0).all()
            else:
                assert {"predicted_grade", "q8"} <= set(scores.columns)
            for split, group in scores.groupby("split"):
                expected = original.loc[original.split.eq(split)]
                assert group.track_id.tolist() == expected.index.tolist()
                assert group.actual_grade.tolist() == expected.stanine_grade.tolist()
                assert group.listens.tolist() == expected.listens.tolist()
        for number in range(1, 9):
            condition = f"condition-{number:02d}"
            seed_dir = output / "seed-42"
            assert (seed_dir / condition / "exposure.csv").read_bytes() == (
                seed_dir / "listens" / condition / "exposure.csv").read_bytes()
        assert (output / "comparison.html").is_file()
        assert (output / "listens-metrics.csv").is_file()
        assert (output / "listens-factorial-effects.csv").is_file()
        regression_metrics = (output / "listens-metrics.csv").read_bytes()
        # A user upgrading a compatible grade-only study can retain its signed checkpoints.
        previous = load_json(output / "study.json")
        previous.pop("tasks")
        previous["schema_version"] = 2
        write_json(output / "study.json", previous)
        study.main(args)
        assert set(load_json(output / "study.json")["tasks"]) == {"stanine", "listens"}
        assert (output / "listens-metrics.csv").read_bytes() == regression_metrics
        assert stamps == {path: (output / path).stat().st_mtime_ns for path in selected}
        with pytest.raises(ValueError, match="--output"):
            study.main([*args, "--seeds", "99"])
    finally:
        torch.set_num_threads(previous_threads)


def test_level9_prepare_train_report_and_reuse(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("fma_level9_study", ROOT / "scripts/fma_level9_study.py")
    level9 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(level9)
    config = fixture_config(tmp_path, groups=("Experimental", "B", "C", "D"))
    text = config.read_text(encoding="utf-8").replace("epochs = 1", "epochs = 4")
    config.write_text("seed = 42\n" + text + "\n[training.early_stopping]\npatience = 1\nmin_delta = 100.0\n",
                      encoding="utf-8")
    output = tmp_path / "output"
    args = ["--config", str(config), "--device", "cpu"]
    level9.main([*args, "--prepare-only"])
    cohorts = load_json(output / "cohorts/cohorts.json")
    assert len(cohorts) == 6 and all(c["status"] == "ready" for c in cohorts.values())
    assert not (output / "seed-42").exists()
    assert not (output / "study.json").exists()
    evaluate = level9.evaluate

    def evaluate_after_selection(*args):
        assert len(load_json(output / "selection.json")["checkpoints"]) == 12
        return evaluate(*args)

    monkeypatch.setattr(level9, "evaluate", evaluate_after_selection)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        level9.main(args)
        costs = pd.read_csv(output / "training-costs.csv")
        assert len(costs) == 12 and costs.stop_epoch.eq(2).all() and costs.stop_reason.eq("patience").all()
        selected = load_json(output / "selection.json")["checkpoints"]
        assert (output / "comparison.html").is_file()
        test_ids = load_json(output / "cohorts/evaluation-ids.json")["test"]
        for checkpoint in selected:
            predictions = pd.read_csv((output / checkpoint).with_name("predictions.csv"))
            test = predictions.loc[predictions.split.eq("test")]
            assert test.track_id.tolist() == test_ids
            assert test.genre.eq("Experimental").sum() == 5
        for number in range(1, 7):
            name = f"condition-{number:02d}"
            directories = [output / "seed-42" / task / name for task in ("stanine", "listens")]
            assert (directories[0] / "exposure.csv").read_bytes() == (directories[1] / "exposure.csv").read_bytes()
        artifacts = [path for name in selected for path in (output / name, (output / name).with_name("predictions.csv"))]
        stamps = [path.stat().st_mtime_ns for path in artifacts]
        level9.main(args)
        assert [path.stat().st_mtime_ns for path in artifacts] == stamps
    finally:
        torch.set_num_threads(previous_threads)
