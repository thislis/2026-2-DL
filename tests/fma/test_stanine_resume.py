from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from music_popularity.fma.stanine import StanineModel


def test_epoch_checkpoint_continues_with_same_best_weights(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    import fma_stanine_train as train

    torch.manual_seed(7)
    architecture = dict(channels=[4] * 4, d_token=8, n_blocks=1, n_heads=2, head_dim=8, dropout=.1)
    source = StanineModel(3, "audio", **architecture)
    sources = {"cnn": source.audio_encoder, "ft": source.tabular_encoder}
    monkeypatch.setattr(train, "encoder", lambda data, kind, seed, device, digest: sources[kind])
    grades = np.array([1, 2, 3, 4, 6, 7, 8, 9, 2, 5, 8])
    manifest = pd.DataFrame({"track_id": np.arange(len(grades)), "artist_id": np.arange(len(grades)),
                             "listens": grades * 100})
    data = SimpleNamespace(n_genres=3, manifest=manifest,
                           indices=lambda split: np.arange(8) if split == "training" else np.arange(8, 11))
    mel = torch.randn(len(grades), 1, 32, 32)
    numeric = torch.randn(len(grades), 148)
    mask = torch.ones(len(grades), 32, dtype=torch.bool)
    inputs = SimpleNamespace(get=lambda rows, genres, neighbors: (mel[rows], numeric[rows], genres[rows],
                                                                  mask[rows], None))
    genres = np.arange(len(grades)) % 3
    config = {"seed": 42, "variant": "audio", "dataset_sha256": "fixture", "architecture": architecture,
              "train_precision": "float32", "training": {"batch_size": 3, "epochs": 2, "patience": 2,
                "encoder_learning_rate": .00005, "learning_rate": .0005, "weight_decay": .0001, "gradient_clip": 1.}}

    def run(path):
        train.fit(data, inputs, grades, config, genres, None, path, "cpu")

    write = train._write_epoch_checkpoint

    def interrupt(path, state):
        write(path, state)
        raise InterruptedError("simulated interruption immediately after checkpoint")

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        run(tmp_path / "full")
        monkeypatch.setattr(train, "_write_epoch_checkpoint", interrupt)
        with pytest.raises(InterruptedError):
            run(tmp_path / "resumed")
        monkeypatch.setattr(train, "_write_epoch_checkpoint", write)
        run(tmp_path / "resumed")
    finally:
        torch.set_num_threads(previous_threads)

    complete_dir = tmp_path / "full/s42-audio"
    resumed_dir = tmp_path / "resumed/s42-audio"
    assert pd.read_csv(resumed_dir / "history.csv").epoch.tolist() == [1, 2]
    assert (complete_dir / "predictions-validation.csv").read_bytes() == (
        resumed_dir / "predictions-validation.csv").read_bytes()
    full_weights = torch.load(complete_dir / "model.pt", weights_only=True)
    resumed_weights = torch.load(resumed_dir / "model.pt", weights_only=True)
    for key, full_tensor in full_weights.items():
        assert torch.equal(full_tensor, resumed_weights[key]), key
    states = [torch.load(tmp_path / branch / "checkpoints/s42-audio.pt", weights_only=True)["model"]
              for branch in ("full", "resumed")]
    for key in states[0]:
        assert torch.equal(states[0][key], states[1][key]), key
