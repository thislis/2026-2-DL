"""FMA train-catalogue Rankit labels and a monotone nine-grade neural head."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.special import ndtr
import torch
from torch import nn
from torch.nn import functional as F

from .common import load_json
from .models.audio_cnn import AudioEncoder
from .models.ft import TabularEncoder


Z_CUTOFFS = np.arange(-1.75, 2.0, 0.5)


def fit_label_spec(counts, track_ids, dataset_sha256):
    counts = np.asarray(counts, dtype=np.float64)
    tracks = np.asarray(track_ids, dtype=np.int64)
    if (counts.ndim != 1 or len(counts) == 0 or tracks.shape != counts.shape
            or len(np.unique(tracks)) != len(tracks) or not np.isfinite(counts).all()
            or (counts < 0).any() or (counts != np.floor(counts)).any()):
        raise ValueError("Rankit fitting requires unique training tracks and nonnegative integer counts")
    ordered = np.sort(counts.astype(np.int64))
    n = len(ordered)
    cutoffs = []
    for percentile in ndtr(Z_CUTOFFS):
        low, high = 0, int(ordered[-1]) + 1
        while low < high:
            pivot = (low + high) // 2
            left = np.searchsorted(ordered, pivot, side="left")
            right = np.searchsorted(ordered, pivot, side="right")
            p = np.clip((left + right) / (2 * n), 0.5 / n, 1 - 0.5 / n)
            if p >= percentile:
                high = pivot
            else:
                low = pivot + 1
        cutoffs.append(low)
    if 1 - .5 / n < ndtr(Z_CUTOFFS[-1]) or len(set(cutoffs)) != 8:
        raise ValueError("Training counts do not resolve eight distinct stanine boundaries")
    return {"schema_version": 1, "cutoffs": cutoffs, "z_cutoffs": Z_CUTOFFS.tolist(),
            "n_training": n, "training_tracks_sha256": hashlib.sha256(np.sort(tracks).astype("<i8").tobytes()).hexdigest(),
            "dataset_sha256": dataset_sha256, "equal_at_cutoff": "upper", "method": "midrank_rankit_stanine"}


def label_grades(counts, cutoffs):
    counts = np.asarray(counts)
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Play counts must be finite and nonnegative")
    return 1 + np.searchsorted(cutoffs, counts, side="right")


def ordinal_loss(logits, grades):
    labels = grades[:, None] > torch.arange(1, 9, device=grades.device)
    return F.binary_cross_entropy_with_logits(logits.float(), labels.float())


def decode_logits(logits):
    q = logits.float().sigmoid()
    edges = torch.cat([torch.ones_like(q[:, :1]), q, torch.zeros_like(q[:, :1])], dim=1)
    return 1 + (logits >= 0).sum(dim=1), edges[:, :-1] - edges[:, 1:]


class StanineModel(nn.Module):
    def __init__(self, n_genres, variant, channels=(32, 64, 128, 128), n_features=148, d_token=64,
                 n_blocks=2, n_heads=4, head_dim=64, dropout=0.1, include_genre=True):
        super().__init__()
        if variant not in {"audio", "neighbors"}:
            raise ValueError(f"Unknown stanine model variant: {variant}")
        self.variant = variant
        self.audio_encoder = AudioEncoder(channels)
        self.tabular_encoder = TabularEncoder(n_genres, n_features, d_token, n_blocks, n_heads, dropout, include_genre)
        self.embedding_norm = nn.LayerNorm(192)
        self.register_buffer("neighbor_mean", torch.zeros(3))
        self.register_buffer("neighbor_scale", torch.ones(3))
        self.head = nn.Sequential(nn.Linear(195 if variant == "neighbors" else 192, head_dim),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_dim, 1, bias=False))
        quantiles = torch.tensor(ndtr(Z_CUTOFFS), dtype=torch.float32).logit()
        self.first_threshold = nn.Parameter(quantiles[0].clone())
        self.threshold_steps = nn.Parameter(quantiles.diff().expm1().log())

    @property
    def gradcam_layer(self):
        return self.audio_encoder.gradcam_layer

    def score_from_embeddings(self, audio_embedding, numeric, genre, neighbor_stats=None):
        tabular = self.tabular_encoder(numeric, genre)
        features = self.embedding_norm(torch.cat([audio_embedding, tabular], dim=1))
        if self.variant == "neighbors":
            if neighbor_stats is None:
                raise ValueError("The neighbors variant requires three raw neighbor statistics")
            neighbors = (neighbor_stats.float().log1p() - self.neighbor_mean) / self.neighbor_scale
            features = torch.cat([features, neighbors], dim=1)
        return self.head(features).squeeze(1)

    def score(self, mel, numeric, genre, mask, neighbor_stats=None):
        return self.score_from_embeddings(self.audio_encoder(mel, mask), numeric, genre, neighbor_stats)

    def logits_from_score(self, score):
        offsets = F.pad(F.softplus(self.threshold_steps).cumsum(0), (1, 0))
        return score.float()[:, None] - (self.first_threshold + offsets)

    def forward(self, mel, numeric, genre, mask, neighbor_stats=None):
        return self.logits_from_score(self.score(mel, numeric, genre, mask, neighbor_stats))

    def expected_grade(self, mel, numeric, genre, mask, neighbor_stats=None):
        return 1 + self(mel, numeric, genre, mask, neighbor_stats).sigmoid().sum(dim=1)


def load_stanine(directory, device="cpu"):
    directory = Path(directory)
    config = load_json(directory / "config.json")
    model = StanineModel(config["n_genres"], config["variant"], **config["architecture"])
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), config
