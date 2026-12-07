"""Small synthetic processed fixtures test contracts, not FMA performance."""

import json

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.evaluation import evaluate, metric_summary, paired_artist_bootstrap
from music_popularity.fma.training import ProcessedDataset, blend, load_run, predict_model, train


@pytest.fixture
def processed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "data/processed/tiny"
    (path / "mel-cache").mkdir(parents=True)
    ids = np.arange(1, 13)
    names = [f"feature_{i}" for i in range(148)]
    rows = pd.DataFrame({"track_id": ids, "split": ["training"] * 8 + ["validation"] * 2 + ["test"] * 2,
                         "genre": ["Folk", "Rock"] * 6, "artist_id": ids,
                         "log_listens": np.arange(12) / 12 + 2})
    rows.to_parquet(path / "manifest.parquet", index=False)
    rng = np.random.default_rng(42)
    features = rng.normal(size=(12, 148))
    # Shuffled parquet order must not change ID-aligned predictions.
    frame = pd.DataFrame(features, columns=names, index=pd.Index(ids, name="track_id"))
    frame.iloc[::-1].to_parquet(path / "acoustic.parquet")
    (path / "feature_schema.json").write_text(json.dumps({"names": names, "groups": {"all": list(range(148))}}))
    (path / "genre_vocab.json").write_text(json.dumps({"UNK": 0, "Folk": 1, "Rock": 2}))
    (path / "preprocess.json").write_text(json.dumps({"sample_rate": 22050}))
    np.savez(path / "stats.npz", numeric_median=np.zeros(148), numeric_mean=np.zeros(148),
             numeric_std=np.ones(148), mel_mean=np.zeros(128), mel_std=np.ones(128))
    for track in ids:
        np.savez(path / "mel-cache" / f"{track}.npz", mel=rng.normal(size=(128, 32)).astype(np.float16),
                 valid_frame_mask=np.ones(32, dtype=bool))
    return path, features


def test_rf_train_reload_and_common_cohort(processed):
    path, raw = processed
    data = ProcessedDataset(path)
    np.testing.assert_allclose(data.numeric, raw, rtol=1e-6, atol=1e-6)
    config = {"kind": "rf", "n_estimators": 4, "max_depth": 2, "n_jobs": 1,
              "training": {"background_size": 3}}
    train(config, "tiny", "rf", seed=7)
    model, settings, metadata = load_run("rf")
    expected = json.loads((path.parents[2] / "runs/rf/smoke_expected.json").read_text())["predicted_log_listens"]
    assert predict_model(model, settings, data, np.array([0]))[0] == pytest.approx(expected)
    with np.load(path.parents[2] / "runs/rf/xai/background.npz") as background:
        assert set(background["track_id"]).issubset(set(range(1, 9)))
    metrics = evaluate("rf", split="test")
    assert metrics["n_tracks"] == 2
    with pytest.raises(FileExistsError):
        train(config, "tiny", "rf")
    changed = pd.read_parquet(path / "manifest.parquet")
    changed.loc[0, "log_listens"] = 100
    changed.to_parquet(path / "manifest.parquet", index=False)
    with pytest.raises(ValueError, match="changed since training"):
        evaluate("rf")


@pytest.mark.parametrize("loss_name,history_column", [
    ("log_mse", "train_mse_log"), ("count_mae", "train_count_mae_scaled"),
])
def test_epoch_restart_matches_uninterrupted_training(processed, monkeypatch, loss_name, history_column):
    import torch
    from music_popularity.fma import training

    torch.set_num_threads(1)
    config = {"kind": "ft", "d_token": 8, "n_heads": 2, "n_blocks": 1, "dropout": 0.2,
              "training": {"epochs": 3, "batch_size": 4, "background_size": 2, "loss": loss_name}}
    train(config, "tiny", "continuous", seed=7)
    original = training._write_epoch_checkpoint
    saved_epochs = []

    def interrupt(path, state):
        original(path, state)
        saved_epochs.append(state["epoch"])
        if len(saved_epochs) == 1:
            raise InterruptedError()

    monkeypatch.setattr(training, "_write_epoch_checkpoint", interrupt)
    with pytest.raises(InterruptedError):
        train(config, "tiny", "resumed", seed=7)
    train(config, "tiny", "resumed", seed=7)
    assert saved_epochs == [1, 2, 3]
    reference, _, _ = load_run("continuous")
    resumed, _, _ = load_run("resumed")
    for name, tensor in reference.state_dict().items():
        torch.testing.assert_close(tensor, resumed.state_dict()[name], atol=0, rtol=0)
    for name in (history_column, "validation_rmse_log"):
        np.testing.assert_array_equal(pd.read_csv("runs/continuous/history.csv")[name],
                                      pd.read_csv("runs/resumed/history.csv")[name])


def test_ft_one_epoch_checkpoint(processed):
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    config = {"kind": "ft", "d_token": 8, "n_heads": 2, "n_blocks": 1, "dropout": 0.0,
              "training": {"epochs": 1, "batch_size": 4, "background_size": 2}}
    train(config, "tiny", "ft", seed=42)
    model, settings, metadata = load_run("ft")
    assert metadata["best_epoch"] == 1
    data = ProcessedDataset(processed[0])
    assert np.isfinite(predict_model(model, settings, data, data.indices("test"))).all()
    train({"kind": "cnn", "channels": [2, 2, 2, 2], "dropout": 0.0,
           "training": {"epochs": 1, "batch_size": 4, "background_size": 2}}, "tiny", "cnn", seed=42)
    blend("ft", "cnn", "c2")
    c2, c2_config, c2_metadata = load_run("c2")
    assert c2_metadata["selection_split"] == "validation"
    assert 0 <= c2_config["weight_ft"] <= 1
    predictions = predict_model(c2, c2_config, data, data.indices("test"))
    assert np.isfinite(predictions).all()
    assert evaluate("c2", split="test")["n_tracks"] == 2


def test_metrics_and_seedwise_bootstrap():
    assert metric_summary([2], [1])["r2_log"] is None
    assert metric_summary([0, 1], [-1, 1])["rmse_log"] == pytest.approx(np.sqrt(0.5))
    actual = np.array([1., 2., 3., 4.])
    a = np.stack([actual + 1, actual - 1])
    b = np.stack([actual, actual])
    result = paired_artist_bootstrap(actual, a, b, ["one", "one", "two", "two"], repeats=30)
    # Averaging predictions first would incorrectly make A perfect.
    assert result["mean_seed_rmse_difference"] == pytest.approx(1)
    assert result["ci95"] == pytest.approx([1, 1])


def test_schema_rejects_unexpected_inputs(processed):
    path, _ = processed
    acoustic = pd.read_parquet(path / "acoustic.parquet")
    acoustic["track.listens"] = 123
    acoustic.to_parquet(path / "acoustic.parquet")
    with pytest.raises(ValueError, match="feature columns"):
        ProcessedDataset(path)


def test_small_pilot_really_trains_unknown_genre(processed, monkeypatch):
    from sklearn.ensemble import RandomForestRegressor
    captured = []
    original_fit = RandomForestRegressor.fit
    def observed_fit(self, x, y, **kwargs):
        captured.append(x.copy())
        return original_fit(self, x, y, **kwargs)
    monkeypatch.setattr(RandomForestRegressor, "fit", observed_fit)
    config = {"kind": "rf", "n_estimators": 2, "n_jobs": 1,
              "training": {"genre_dropout": 0.05, "background_size": 2}}
    # This seed has no Bernoulli successes for eight training rows at p=.05.
    train(config, "tiny", "unk-first", seed=42)
    train(config, "tiny", "unk-repeat", seed=42)
    assert captured[0][:, 148].sum() >= 1  # UNK one-hot really reached estimator.fit.
    np.testing.assert_array_equal(captured[0], captured[1])
    _, _, metadata = load_run("unk-first")
    assert metadata["genre_dropout_count"] >= 1
    data = ProcessedDataset(processed[0])
    assert np.all(data.genres[data.indices("validation")] > 0)
