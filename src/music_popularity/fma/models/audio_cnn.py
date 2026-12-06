"""Small two-convolution blocks with explicit valid-frame pooling."""

import torch
from torch import nn
from torch.nn import functional as F


class AudioEncoder(nn.Module):
    output_dim = 128

    def __init__(self, channels=(32, 64, 128, 128)):
        super().__init__()
        if len(channels) != 4 or any(not isinstance(c, int) or c < 1 for c in channels):
            raise ValueError("channels must contain four positive integers")
        blocks = []
        in_channels = 1
        for channels_out in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(in_channels, channels_out, 3, padding=1),
                nn.BatchNorm2d(channels_out), nn.ReLU(),
                nn.Conv2d(channels_out, channels_out, 3, padding=1),
                nn.BatchNorm2d(channels_out), nn.ReLU(),
            ))
            in_channels = channels_out
        self.blocks = nn.ModuleList(blocks)
        self.projection = nn.Identity() if in_channels == 128 else nn.Linear(in_channels, 128)

    @property
    def gradcam_layer(self):
        return self.blocks[-1][3]

    def forward(self, mel, valid_frame_mask):
        if mel.ndim != 4 or mel.shape[1] != 1 or mel.shape[2] < 16 or mel.shape[3] < 8:
            raise ValueError("Mel input must have shape [B, 1, F>=16, T>=8]")
        if valid_frame_mask is None:
            valid_frame_mask = torch.ones((len(mel), mel.shape[-1]), device=mel.device, dtype=torch.bool)
        if valid_frame_mask.shape != (len(mel), mel.shape[-1]):
            raise ValueError("valid_frame_mask must match [B,T]")
        mask = valid_frame_mask[:, None, None, :].to(dtype=mel.dtype)
        if not bool((mask.sum(dim=-1) > 0).all()):
            raise ValueError("Each clip must have at least one valid frame")
        # Explicitly remove padded input values before any convolution. Masking at
        # every block prevents padded activations entering later pooling stages.
        x = mel * mask
        for block, kernel in zip(self.blocks, ((2, 2), (2, 2), (2, 2), (2, 1))):
            x = block(x) * mask
            x = F.avg_pool2d(x, kernel)
            mask = F.avg_pool2d(mask, (1, kernel[1]))
            mask = (mask > 0).to(dtype=x.dtype)
            x = x * mask
        pooled = x.sum(dim=(2, 3)) / (mask.sum(dim=(2, 3)) * x.shape[2]).clamp_min(1)
        return self.projection(pooled)


class AudioRegressor(nn.Module):
    kind = "cnn"

    def __init__(self, n_genres, channels=(32, 64, 128, 128), include_genre=True,
                 genre_embedding_dim=16, head_dim=64, dropout=0.1, **unused):
        super().__init__()
        if not 0 <= dropout < 1 or head_dim < 1 or genre_embedding_dim < 1:
            raise ValueError("Invalid dropout/head dimensions")
        self.include_genre = bool(include_genre)
        self.audio_encoder = AudioEncoder(channels)
        self.genre_embedding = nn.Embedding(n_genres, genre_embedding_dim) if include_genre else None
        self.head = nn.Sequential(nn.Linear(128 + (genre_embedding_dim if include_genre else 0), head_dim),
                                  nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_dim, 1))

    @property
    def gradcam_layer(self):
        return self.audio_encoder.gradcam_layer

    def forward(self, mel, x_num, genre_id, valid_frame_mask):
        audio = self.audio_encoder(mel, valid_frame_mask)
        if self.include_genre:
            audio = torch.cat([audio, self.genre_embedding(genre_id)], dim=1)
        return self.head(audio).squeeze(-1)
