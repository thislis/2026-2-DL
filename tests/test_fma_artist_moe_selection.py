from pathlib import Path
import sys

import pandas as pd
import pytest
import torch

from music_popularity.fma.common import file_hash, load_json, object_hash, write_json
from scripts import fma_artist_moe_select as selector


def make_run(root, arm, seed, errors):
    path = root / f"{arm}-{seed}"
    path.mkdir()
    ds = root / "dataset"
    ds.mkdir(exist_ok=True)
    for name in ("dataset.json", "manifest.parquet"):
        (ds / name).touch()
    cfg = dict.fromkeys(selector.BUDGET, 1)
    cfg.update(seed=seed, dataset=str(ds), history_mode="none", epochs=50,
               early_stopping={"patience": 7, "min_delta": 0.001})
    write_json(path / "protocol.json", dict(
        config=cfg, condition=arm, best_step=1, completed_epochs=8, selection="RMSE-log",
        dataset_sha256=file_hash(ds / "dataset.json"), manifest_sha256=file_hash(ds / "manifest.parquet"),
        names_sha256=object_hash(["x"]), best_medium_mae=errors[0], model_args={}, history_stats={},
        history_sha256=None))
    torch.save(dict(model={"weight": torch.ones((1, 1))}, step=1, model_args={}, history_stats={}),
               path / "model.pt")
    pd.DataFrame(dict(track_id=[8, 3], source=["Medium", "Large"], genre=["Jazz", "Rock"],
                      split="validation", stanine_grade=[2, 7], listens=[400, 3000],
                      prediction=[400 + errors[0], 3000 + errors[1]], condition=arm,
                      seed=seed)).to_parquet(path / "validation-predictions.parquet")
    return selector.load_run(path)


def test_validation_only_does_not_open_dataset_and_refuses_replacement(tmp_path, monkeypatch):
    a = make_run(tmp_path, "D0", 42, [10, 100])
    b = make_run(tmp_path, "D1", 42, [9, 101])
    output = tmp_path / "selection"
    monkeypatch.setattr(selector, "load_frame", lambda *a, **kw: pytest.fail("unexpected dataset read"))
    monkeypatch.setattr(sys, "argv", ["select", "--baseline", str(a["path"]), "--candidate", str(b["path"]),
                                     "--output", str(output)])
    selector.main()
    assert load_json(output / "selection.json")["selected"] == "baseline"
    assert (output / "selection.md").is_file()
    with pytest.raises(FileExistsError):
        selector.main()


def test_same_budget_allows_early_stopping_at_different_epochs(tmp_path):
    a = make_run(tmp_path, "D0", 42, [10, 100])
    b = make_run(tmp_path, "D1", 42, [9, 100])
    b["protocol"]["completed_epochs"] = 12
    report = selector.select(a, b)
    assert report["selected"] == "candidate"
    assert report["candidate"]["completed_epochs"] == 12
    b["protocol"]["config"]["early_stopping"]["patience"] += 1
    with pytest.raises(ValueError, match="early stopping"):
        selector.select(a, b)


def test_reject_wrong_seed_and_mismatched_targets(tmp_path):
    a = make_run(tmp_path, "D0", 42, [10, 100])
    b = make_run(tmp_path, "D1", 42, [8, 99])
    with pytest.raises(ValueError, match="seed-42"):
        selector.select(a, make_run(tmp_path, "D1", 2026, [8, 99]))
    b["tracks"].loc[0, "listens"] += 1
    with pytest.raises(ValueError, match="validation tracks"):
        selector.select(a, b)


def test_frozen_evaluation_uses_only_supplied_synthetic_test_rows(tmp_path, monkeypatch):
    a = make_run(tmp_path, "D0", 42, [10, 100])
    b = make_run(tmp_path, "D1", 42, [8, 99])
    validation = a["tracks"].assign(split="validation")
    test = validation.iloc[:1].assign(track_id=42, source="Medium", split="test")
    frame = pd.concat([validation, test], ignore_index=True)

    def load(dataset, include_test):
        assert Path(dataset) == tmp_path / "dataset" and include_test
        return frame, ["x"]

    def predict(model, rows, cfg, condition, device):
        assert rows.track_id.tolist() == [42]
        return rows.assign(condition=condition, seed=cfg["seed"], prediction=3000.)

    monkeypatch.setattr(selector, "load_frame", load)
    monkeypatch.setattr(selector, "FusionRows", lambda test_rows, *args: test_rows)
    monkeypatch.setattr(selector, "ArtistMoE", lambda: torch.nn.Linear(1, 1, bias=False))
    monkeypatch.setattr(selector, "predict", predict)
    selector.evaluate_test(a, b, tmp_path, torch.device("cpu"), None)
    predictions = pd.read_parquet(tmp_path / "test-predictions.parquet")
    assert len(predictions) == 2
    assert set(predictions.condition) == {"baseline-D0", "candidate-D1"}
