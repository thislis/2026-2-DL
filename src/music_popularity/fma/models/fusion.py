"""Concatenate learned audio and tabular representations for regression."""

import torch
from torch import nn

from .audio_cnn import AudioEncoder
from .ft import TabularEncoder


class FusionRegressor(nn.Module):
    kind = "fusion"

    def __init__(self, n_genres, channels=(32, 64, 128, 128), n_features=148, d_token=64,
                 n_blocks=2, n_heads=4, dropout=0.1, include_genre=True, head_dim=64, **unused):
        super().__init__()
        if head_dim < 1:
            raise ValueError("head_dim must be positive")
        self.include_genre = bool(include_genre)
        self.audio_encoder = AudioEncoder(channels)
        self.tabular_encoder = TabularEncoder(n_genres, n_features, d_token, n_blocks,
                                              n_heads, dropout, include_genre)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, head_dim), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_dim, 1))

    @property
    def gradcam_layer(self):
        return self.audio_encoder.gradcam_layer

    def forward_from_embeddings(self, audio_embedding, x_num, genre_id):
        tabular = self.tabular_encoder(x_num, genre_id)
        return self.head(torch.cat([audio_embedding, tabular], dim=1)).squeeze(-1)

    def forward(self, mel, x_num, genre_id, valid_frame_mask):
        return self.forward_from_embeddings(self.audio_encoder(mel, valid_frame_mask), x_num, genre_id)
