"""Residual count head shared by the catalog experiment and file inference."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import build_model


STAT_COLUMNS = ("trimmed_mean", "p90", "n_neighbors")


def positive_target_mape(predicted_counts, positive_counts):
    """Fractional MAPE for a batch whose zero-count targets have already been removed."""
    return (1 - predicted_counts / positive_counts).abs().mean()


def neighbor_normalization(training_stats):
    logs = np.log1p(np.asarray(training_stats, dtype=np.float64))
    mean = logs.mean(axis=0)
    std = logs.std(axis=0)
    return {"log_mean": mean.tolist(), "log_scale": np.where(std > 1e-7, std, 1.0).tolist()}


class ResidualCountModel(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, dropout, normalization):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.embedding_norm = nn.LayerNorm(embedding_dim) if embedding_dim else None
        self.register_buffer("log_mean", torch.tensor(normalization["log_mean"], dtype=torch.float32))
        self.register_buffer("log_scale", torch.tensor(normalization["log_scale"], dtype=torch.float32))
        self.head = nn.Sequential(
            nn.Linear(len(STAT_COLUMNS) + embedding_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, stats, embedding=None):
        """Return adjusted log1p(count). The zero residual gives the trimmed mean."""
        logs = stats.float().log1p()
        features = (logs - self.log_mean) / self.log_scale
        if self.embedding_norm is not None:
            if embedding is None:
                raise ValueError("The audio residual head requires a frozen CNN/FT embedding")
            features = torch.cat([features, self.embedding_norm(embedding)], dim=-1)
        residual = self.head(features).squeeze(-1)
        return logs[:, 0] + residual

    def predict_count(self, stats, embedding=None):
        return self(stats, embedding).double().expm1().clamp_min(0)


class DirectCountModel(nn.Module):
    """The original fusion head, with the same seeded initialization as arm A."""

    def __init__(self, architecture, n_genres):
        super().__init__()
        self.head = build_model(architecture, n_genres).head

    def forward(self, stats, embedding):
        return self.head(embedding).squeeze(-1)

    def predict_count(self, stats, embedding):
        return self(stats, embedding).double().expm1().clamp_min(0)


def build_count_head(config):
    if config["variant"] == "direct":
        return DirectCountModel(**config["model"])
    return ResidualCountModel(**config["model"])


def load_residual(directory, device="cpu"):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    stat_columns = [] if config["variant"] == "direct" else list(STAT_COLUMNS)
    if config["schema_version"] != 1 or config["stat_columns"] != stat_columns:
        raise ValueError("Unsupported similar-track model input schema")
    model = build_count_head(config).to(device)
    model.load_state_dict(torch.load(directory / "head.pt", map_location=device, weights_only=True))
    return model.eval(), config
