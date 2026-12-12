from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from music_popularity.fma.common import file_hash, load_json, write_json
from music_popularity.fma.imbalance_inputs import fit_normalization
from music_popularity.fma import imbalance_training as training


@pytest.fixture
def experiment_inputs(tmp_path):
    dataset = tmp_path / "data"
    packed = tmp_path / "packed"
    packed.mkdir()
    dataset.mkdir()
    track_ids = [21, 11, 4, 3, 25, 37, 8, 99]
    manifest = pd.DataFrame({
        "track_id": track_ids, "artist_id": [1, 2, 1, 3, 2, 3, 3, 4],
        "genre": ["A", "B", "A", "A", "B", "A", "B", "A"],
        "split": ["training"] * 4 + ["validation"] * 2 + ["test"] * 2,
        "listens": [12, 35, 89, 99, 22, 13, 4, 230],
        "stanine_grade": [2, 4, 6, 7, 3, 2, 1, 8],
    })
    manifest.to_parquet(dataset / "manifest.parquet", index=False)
    names = [f"feature_{i}" for i in range(148)]
    rng = np.random.default_rng(2026)
    acoustic = pd.DataFrame(rng.standard_normal((8, 148)), index=pd.Index(track_ids, name="track_id"), columns=names)
    acoustic.iloc[::-1].to_parquet(dataset / "acoustic.parquet")
    write_json(dataset / "feature_schema.json", {"names": names})
    write_json(dataset / "genre_vocab.json", {"UNK": 0, "A": 1, "B": 2})
    write_json(dataset / "reference-label-spec.json", {"cutoffs": [6, 9, 12, 25, 60, 90, 120, 400]})
    files = {name: file_hash(dataset / name) for name in ("feature_schema.json", "genre_vocab.json", "acoustic.parquet")}
    write_json(dataset / "features-complete.json", {"files": files})
    source_hashes = {"manifest": file_hash(dataset / "manifest.parquet"),
                     "features": file_hash(dataset / "features-complete.json"),
                     "labels": file_hash(dataset / "reference-label-spec.json")}
    write_json(packed / "source.json", {k: source_hashes[k] for k in ("manifest", "features")})
    np.save(packed / "track_ids.npy", track_ids)
    np.save(packed / "mels.npy", rng.standard_normal((8, 128, 8)).astype(np.float16))
    np.save(packed / "masks.npy", np.ones((8, 8), dtype=bool))
    return training.ExperimentInputs(dataset, manifest, tmp_path / "output", "cpu", source_hashes, packed_dir=packed)


def test_training_normalization_and_replacement_weights():
    raw = np.array([[1.0, 2.0], [9.0, np.nan], [101.0, 102.0]])
    mels = np.array([[[1, 3, 1000], [2, 4, 1000]], [[5, 2000, 2000], [6, 2000, 2000]],
                     [[5000, 5000, 5000], [5000, 5000, 5000]]])
    masks = np.array([[True, True, False], [True, False, False], [True, True, True]])
    stats = fit_normalization(raw, mels, masks, [0, 1])
    np.testing.assert_allclose(stats["numeric_median"], [5, 2])
    np.testing.assert_allclose(stats["numeric_mean"], [5, 2])
    np.testing.assert_allclose(stats["numeric_std"], [4, 1e-6])
    np.testing.assert_allclose(stats["mel_mean"], [3, 4])
    np.testing.assert_allclose(stats["mel_std"], [np.std([1, 3, 5]), np.std([2, 4, 6])])
    np.testing.assert_allclose(training.sampling_weights(["A", "A", "B"], True), [2**-0.5, 2**-0.5, 1])
    np.testing.assert_array_equal(training.sampling_weights(["A", "A", "B"], False), [1, 1, 1])


def test_packed_track_order_mismatch_is_rejected(experiment_inputs):
    path = experiment_inputs.packed_dir / "track_ids.npy"
    np.save(path, np.load(path)[::-1])
    with pytest.raises(ValueError, match="Packed Mel track IDs"):
        experiment_inputs.normalization([21, 11, 4, 3])


@pytest.fixture
def fit_options():
    params = {"epochs": 2, "batch_size": 2, "learning_rate": .0005, "encoder_learning_rate": .00005,
              "weight_decay": .0001, "gradient_clip": 1., "genre_dropout": .2}
    architecture = {"channels": [1, 1, 1, 1], "d_token": 4, "n_blocks": 1, "n_heads": 1, "head_dim": 4}
    return {"condition": "baseline", "train_ids": [21, 11, 4, 3], "common_validation_ids": [37, 25],
            "weighted": False, "seed": 42, "draws_per_epoch": 5, "architecture": architecture,
            "training": params, "experiment_hash": "fixture"}


@pytest.mark.parametrize("task, train_column, selection_column", [
    ("stanine", "training_bce", "validation_macro_genre_mae"),
    ("listens", "train_mse_log", "validation_rmse_log"),
])
def test_resume_matches_uninterrupted_training(experiment_inputs, fit_options, tmp_path, monkeypatch,
                                              task, train_column, selection_column):
    options = fit_options if task == "stanine" else {**fit_options, "task": task}
    other_task = "listens" if task == "stanine" else "stanine"
    interrupted = tmp_path / "interrupted"
    complete = tmp_path / "complete"
    weighted = tmp_path / "weighted"
    write_checkpoint = training._write_epoch_checkpoint

    def stop_after_first_epoch(path, state):
        if task == "stanine":
            state = {**state, "config": {key: value for key, value in state["config"].items() if key != "task"}}
        write_checkpoint(path, state)
        if Path(path).name == "recent.pt":
            raise InterruptedError("synthetic interruption")

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(training, "_write_epoch_checkpoint", stop_after_first_epoch)
            with pytest.raises(InterruptedError, match="synthetic interruption"):
                training.fit_condition(experiment_inputs, interrupted, **options)
        assert not (interrupted / "best.pt").exists()
        with pytest.raises(ValueError, match="Recent checkpoint differs"):
            training.fit_condition(experiment_inputs, interrupted, **{**options, "task": other_task})
        resumed = training.fit_condition(experiment_inputs, interrupted, **options)
        uninterrupted = training.fit_condition(experiment_inputs, complete, **options)
        assert training.fit_condition(experiment_inputs, interrupted, **options) == resumed
        with pytest.raises(ValueError, match="Completed condition differs"):
            training.fit_condition(experiment_inputs, complete, **{**options, "task": other_task})
        with pytest.raises(ValueError, match="Completed condition differs"):
            training.fit_condition(experiment_inputs, complete, **{**options, "experiment_hash": "other"})
        training.fit_condition(experiment_inputs, weighted, **{**options, "condition": "weighted", "weighted": True})
        selection = load_json(interrupted / "selection.json")
        assert selection == load_json(complete / "selection.json")
        assert selection["initial_model_sha256"] == load_json(weighted / "selection.json")["initial_model_sha256"]
        assert load_json(interrupted / "config.json")["normalization_sha256"] == load_json(
            weighted / "config.json")["normalization_sha256"]
        for filename in ("history.csv", "exposure.csv", "exposure-total.csv"):
            assert (interrupted / filename).read_bytes() == (complete / filename).read_bytes()
        history = pd.read_csv(interrupted / "history.csv")
        assert history.draws.tolist() == [5, 5]
        assert history.optimizer_steps.tolist() == [3, 3]
        assert np.isfinite(history[train_column]).all()
        assert selection["epoch"] == 1 + history[selection_column].idxmin()
        assert selection[selection_column] == pytest.approx(history[selection_column].min())
        exposure = pd.read_csv(interrupted / "exposure.csv")
        assert exposure.groupby("epoch").draws.sum().tolist() == [5, 5]
        assert (exposure.unique_artists <= exposure.unique_tracks).all()
        assert (exposure.unique_tracks <= exposure.draws).all()
        assert (exposure.unique_tracks <= exposure.genre.map({"A": 3, "B": 1})).all()
        a = training.predict_condition(experiment_inputs, resumed, [99, 8], split="test")
        b = training.predict_condition(experiment_inputs, uninterrupted, [99, 8], split="test")
        pd.testing.assert_frame_equal(a, b)
        assert a.track_id.tolist() == [99, 8]
        assert a.grade.tolist() == [8, 1]
        if task == "listens":
            assert a.columns.tolist() == ["track_id", "artist_id", "genre", "listens", "grade",
                                          "predicted_log_listens", "predicted_listens"]
            np.testing.assert_allclose(a.predicted_listens, np.maximum(0, np.expm1(a.predicted_log_listens)))
            val = training.predict_condition(experiment_inputs, resumed, [37, 25], split="validation")
            expected = np.sqrt(np.mean((val.predicted_log_listens - np.log1p(val.listens)) ** 2))
            assert selection[selection_column] == pytest.approx(expected)
        else:
            saved = torch.load(uninterrupted, weights_only=True)
            saved["config"].pop("task")
            write_json(complete / "config.json", saved["config"])
            saved["artifacts"]["config.json"] = file_hash(complete / "config.json")
            write_checkpoint(uninterrupted, saved)
            assert training.fit_condition(experiment_inputs, complete, **options) == uninterrupted
            legacy = training.predict_condition(experiment_inputs, uninterrupted, [99, 8], split="test")
            pd.testing.assert_frame_equal(a, legacy)
        with pytest.raises(ValueError, match="outside its test split"):
            training.predict_condition(experiment_inputs, resumed, [25], split="test")
    finally:
        torch.set_num_threads(original_threads)


def test_regression_targets_and_unclipped_validation(experiment_inputs, fit_options, tmp_path, monkeypatch):
    # Keep log predictions negative to check that validation scores the raw output.
    def constant_prediction(model, mel, *_):
        return model.head[-1].bias.expand(len(mel)) - 2

    regression_loss = training.regression_loss
    observed_labels = []

    def record_labels(prediction, target, loss_name):
        assert loss_name == "log_mse"
        observed_labels.extend(target.detach().cpu().numpy())
        return regression_loss(prediction, target, loss_name)

    monkeypatch.setattr(training.FusionRegressor, "forward", constant_prediction)
    monkeypatch.setattr(training, "regression_loss", record_labels)
    options = {**fit_options, "task": "listens", "training": {**fit_options["training"], "epochs": 1}}
    with pytest.raises(ValueError, match="complete original validation split"):
        training.fit_condition(experiment_inputs, tmp_path / "partial", **{**options, "common_validation_ids": [37]})

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = training.fit_condition(experiment_inputs, tmp_path / "counts", **options)
        ordinal = training.fit_condition(experiment_inputs, tmp_path / "grades", **{**options, "task": "stanine"})
        assert (checkpoint.parent / "exposure.csv").read_bytes() == (ordinal.parent / "exposure.csv").read_bytes()
        weights = torch.ones(4, dtype=torch.float64)
        draws = torch.multinomial(weights, 5, replacement=True, generator=torch.Generator().manual_seed(42))
        np.testing.assert_allclose(observed_labels, np.log1p(np.array([12, 35, 89, 99]))[draws.numpy()])
        validation = training.predict_condition(experiment_inputs, checkpoint, [37, 25], split="validation")
        assert (validation.predicted_log_listens < 0).all()
        assert validation.predicted_listens.tolist() == [0.0, 0.0]
        expected = np.sqrt(np.mean((np.log1p(validation.listens) - validation.predicted_log_listens) ** 2))
        assert load_json(checkpoint.parent / "selection.json")["validation_rmse_log"] == pytest.approx(expected)

        for invalid, message in ((float("nan"), "Nonfinite listens predictions"),
                                 (1000.0, "Nonfinite listen-count predictions")):
            monkeypatch.setattr(training.FusionRegressor, "forward",
                                lambda model, mel, *args: torch.full((len(mel),), invalid))
            with pytest.raises(ValueError, match=message):
                training.predict_condition(experiment_inputs, checkpoint, [99, 8], split="test")
    finally:
        torch.set_num_threads(original_threads)


@pytest.mark.parametrize("interrupted_epoch", [6, 7])
def test_early_stopping_resume_at_patience_boundary(experiment_inputs, fit_options, tmp_path, monkeypatch,
                                                     interrupted_epoch):
    params = {**fit_options["training"], "epochs": 10, "early_stopping": {"patience": 3, "min_delta": .25}}
    options = {**fit_options, "training": params, "task": "listens"}
    # Epoch 3 improves by exactly min_delta, epoch 4 exceeds it, and epoch 7 ties epoch 6.
    errors = [1.0, .875, .75, .625, .5625, .5, .5]
    monkeypatch.setattr(training, "_log_targets", lambda inputs, rows: np.zeros(len(rows)))
    write_checkpoint = training._write_epoch_checkpoint

    def interrupt(path, state):
        write_checkpoint(path, state)
        if path.name == "recent.pt" and len(state["history"]) == interrupted_epoch:
            raise InterruptedError("interrupt after saving a completed epoch")

    def use_validation_history():
        values = iter(errors)
        monkeypatch.setattr(training, "_predict", lambda model, batch, rows, size, task: np.full(len(rows), next(values)))

    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        use_validation_history()
        full = training.fit_condition(experiment_inputs, tmp_path / "full", **options)
        use_validation_history()
        with monkeypatch.context() as patch:
            patch.setattr(training, "_write_epoch_checkpoint", interrupt)
            with pytest.raises(InterruptedError):
                training.fit_condition(experiment_inputs, tmp_path / "resumed", **options)
        resumed = training.fit_condition(experiment_inputs, tmp_path / "resumed", **options)
        expected = load_json(full.parent / "selection.json")
        actual = load_json(resumed.parent / "selection.json")
        assert actual.pop("elapsed_seconds") > 0 and expected.pop("elapsed_seconds") > 0
        assert actual == expected
        assert (actual["stop_reason"], actual["completed_epochs"], actual["epoch"]) == ("patience", 7, 6)
        assert actual["optimizer_steps"] == 21
        history = pd.read_csv(resumed.parent / "history.csv")
        assert history.epochs_without_improvement.tolist() == [0, 1, 2, 0, 1, 2, 3]
        assert history.early_stop_reference.tolist() == [1, 1, 1, .625, .625, .625, .625]
    finally:
        torch.set_num_threads(original_threads)


def test_held_out_genre_uses_unk_for_validation_and_saved_predictions(experiment_inputs, fit_options, tmp_path,
                                                                      monkeypatch):
    params = {**fit_options["training"], "epochs": 1, "early_stopping": {"patience": 5, "min_delta": .001}}
    options = {**fit_options, "train_ids": [21, 4, 3], "training": params, "unknown_unseen_genres": True}
    observed = []
    original_predict = training._predict

    def record_inputs(model, batch, rows, batch_size, task):
        observed.append(batch(rows)[2].tolist())
        return original_predict(model, batch, rows, batch_size, task)

    monkeypatch.setattr(training, "_predict", record_inputs)
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        checkpoint = training.fit_condition(experiment_inputs, tmp_path / "held-out", **options)
        assert load_json(checkpoint.parent / "selection.json")["stop_reason"] == "max_epochs"
        scored = training.predict_condition(experiment_inputs, checkpoint, [8, 99], split="test")
        assert observed == [[1, 0], [0, 1]]
        assert scored.genre.tolist() == ["B", "A"]
        assert experiment_inputs.genres.tolist() == [1, 2, 1, 1, 2, 1, 2, 1]
    finally:
        torch.set_num_threads(original_threads)
