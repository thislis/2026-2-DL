"""Shared adapters which keep XAI outside inference_mode and fix other branches."""

from hashlib import sha256
import json

import numpy as np
import torch


def device_of(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def tensors(model, clip):
    device = device_of(model)
    # torch.tensor copies arrays rather than reusing inference-only tensors.
    mel = torch.tensor(np.asarray(clip.mel), dtype=torch.float32, device=device).unsqueeze(0)
    numeric = torch.tensor(np.asarray(clip.x_num), dtype=torch.float32, device=device).unsqueeze(0)
    genre = torch.tensor([int(clip.genre_id)], dtype=torch.long, device=device)
    mask = torch.tensor(np.asarray(clip.valid_frame_mask), dtype=torch.bool, device=device).unsqueeze(0)
    if mel.ndim != 4 or numeric.ndim != 2 or mask.shape != (1, mel.shape[-1]):
        raise ValueError("Invalid single-clip shape for explanation")
    if not torch.isfinite(mel).all() or not torch.isfinite(numeric).all() or not mask.any():
        raise ValueError("Explanation requires finite inputs and valid frames")
    return mel, numeric, genre, mask


def fixed_audio_forward(model, numeric, genre, mask):
    """Explain only Mel; replicate the same numeric, genre and mask for IG steps."""
    def forward(mel):
        result = model(mel, numeric.expand(len(mel), -1), genre.expand(len(mel)),
                       mask.expand(len(mel), -1))
        if result.shape != (len(mel),):
            raise ValueError("Regression output must be [B], not [B,1]")
        return result
    return forward


def baseline_tensor(clip, mel, options):
    name = options.get("baseline", "silence")
    if name == "train_mean":
        return torch.zeros_like(mel), name
    if name not in ("silence", "preprocessed_silence"):
        raise ValueError(f"Unsupported IG baseline: {name}")
    value = options.get("baseline_mel", getattr(clip, "baseline_mel", None))
    if value is None:
        raise ValueError("A preprocessed silence baseline is required; normalized zero is not silence")
    baseline = torch.tensor(np.asarray(value), device=mel.device, dtype=torch.float32)
    if baseline.ndim == 3:
        baseline = baseline.unsqueeze(0)
    if baseline.shape != mel.shape or not torch.isfinite(baseline).all():
        raise ValueError("Silence baseline must match the finite input Mel shape")
    return baseline, "silence"


def finite_scalar(value, name="output"):
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"Non-finite {name}")
    return value


def background_hash(*arrays, context=None):
    """Identity for the actual rows used, including order, dtype and shape."""
    digest = sha256()
    for value in arrays:
        array = np.ascontiguousarray(value)
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.tobytes())
    digest.update(json.dumps(context or {}, sort_keys=True, ensure_ascii=False).encode())
    return digest.hexdigest()
