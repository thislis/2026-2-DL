"""Project FT-style tokenizer/PreNorm/ReGLU model, not an rtdl checkpoint loader.

Architecture reference: Gorishniy et al., Revisiting Deep Learning Models for
Tabular Data (2021), https://github.com/yandex-research/rtdl-revisiting-models.
This is an independent compact implementation; no upstream source is vendored.
"""

import math

import torch
from torch import nn


class ReGLU(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=-1)
        return a * torch.relu(b)


class FTBlock(nn.Module):
    def __init__(self, d_token, n_heads, dropout, first=False):
        super().__init__()
        self.attention_norm = nn.Identity() if first else nn.LayerNorm(d_token)
        self.attention = nn.MultiheadAttention(d_token, n_heads, dropout=dropout, batch_first=True)
        self.residual_dropout = nn.Dropout(dropout)
        hidden = max(1, int(d_token * 4 / 3))
        self.ffn = nn.Sequential(nn.LayerNorm(d_token), nn.Linear(d_token, 2 * hidden),
                                 ReGLU(), nn.Dropout(dropout), nn.Linear(hidden, d_token))

    def forward(self, tokens):
        normalized = self.attention_norm(tokens)
        attention, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + self.residual_dropout(attention)
        return tokens + self.residual_dropout(self.ffn(tokens))


class TabularEncoder(nn.Module):
    output_dim = 64

    def __init__(self, n_genres, n_features=148, d_token=64, n_blocks=2, n_heads=4,
                 dropout=0.1, include_genre=True):
        super().__init__()
        if n_features < 1 or d_token < 1 or n_heads < 1 or d_token % n_heads or n_blocks < 1:
            raise ValueError("Invalid FT dimensions; d_token must be divisible by n_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        self.n_features = n_features
        self.include_genre = bool(include_genre)
        self.numeric_weight = nn.Parameter(torch.empty(n_features, d_token))
        self.numeric_bias = nn.Parameter(torch.empty(n_features, d_token))
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        self.genre_embedding = nn.Embedding(n_genres, d_token) if include_genre else None
        for value in (self.numeric_weight, self.numeric_bias, self.cls_token):
            nn.init.uniform_(value, -1 / math.sqrt(d_token), 1 / math.sqrt(d_token))
        self.blocks = nn.ModuleList([FTBlock(d_token, n_heads, dropout, first=i == 0)
                                     for i in range(n_blocks)])
        self.output_norm = nn.LayerNorm(d_token)
        self.projection = nn.Identity() if d_token == 64 else nn.Linear(d_token, 64)

    def forward(self, x_num, genre_id):
        if x_num.ndim != 2 or x_num.shape[1] != self.n_features:
            raise ValueError(f"Expected [B,{self.n_features}] numeric input")
        tokens = x_num.unsqueeze(-1) * self.numeric_weight + self.numeric_bias
        if self.include_genre:
            tokens = torch.cat([tokens, self.genre_embedding(genre_id).unsqueeze(1)], dim=1)
        tokens = torch.cat([tokens, self.cls_token.expand(len(x_num), -1, -1)], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.projection(torch.relu(self.output_norm(tokens[:, -1])))


class TabularRegressor(nn.Module):
    kind = "ft"

    def __init__(self, n_genres, n_features=148, d_token=64, n_blocks=2, n_heads=4,
                 dropout=0.1, include_genre=True, **unused):
        super().__init__()
        self.include_genre = bool(include_genre)
        self.tabular_encoder = TabularEncoder(n_genres, n_features, d_token, n_blocks,
                                              n_heads, dropout, include_genre)
        self.head = nn.Linear(64, 1)

    def forward(self, mel, x_num, genre_id, valid_frame_mask):
        return self.head(self.tabular_encoder(x_num, genre_id)).squeeze(-1)
