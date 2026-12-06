"""Matched-area deletion controls and model-randomization diagnostics."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from .common import tensors, fixed_audio_forward, baseline_tensor


def _patches(shape, valid_frames, frequency_width, time_width):
    grid = np.arange(np.prod(shape)).reshape(shape)
    chunks = []
    for f in range(0, shape[0], frequency_width):
        for t in range(0, shape[1], time_width):
            patch = grid[f:f + frequency_width, t:t + time_width]
            valid = np.broadcast_to(valid_frames[t:t + time_width], patch.shape)
            cells = patch[valid]
            if len(cells):
                chunks.append(cells)
    return chunks


def deletion_controls(model, clip, attribution, method, options):
    mel, numeric, genre, mask = tensors(model, clip)
    forward = fixed_audio_forward(model, numeric, genre, mask)
    values = np.asarray(attribution["values"], dtype=float)
    valid = np.asarray(clip.valid_frame_mask, dtype=bool)
    if values.shape != tuple(mel.shape[-2:]):
        raise ValueError("Deletion attribution shape does not match Mel")
    fractions = list(options.get("mask_fractions", [0.05, 0.10, 0.20]))
    repeats = int(options.get("random_repeats", 20))
    frequency_width = int(options.get("patch_mel_bins", 8))
    time_width = int(options.get("patch_frames", round(0.5 * 22050 / 512)))
    if repeats < 1 or frequency_width < 1 or time_width < 1 or any(not 0 < f < 1 for f in fractions):
        raise ValueError("Invalid deletion-control settings")
    patches = _patches(values.shape, valid, frequency_width, time_width)
    flat = values.reshape(-1)
    scopes = {"positive": [max(0, float(flat[p].sum())) for p in patches]}
    if method == "ig":
        scopes["negative"] = [max(0, float(-flat[p].sum())) for p in patches]
        scopes["absolute"] = [float(np.abs(flat[p]).sum()) for p in patches]
    mean_baseline = torch.zeros_like(mel)
    baselines = {"train_mean": mean_baseline}
    baseline_errors = {}
    try:
        baselines["silence"] = baseline_tensor(clip, mel, {**options, "baseline": "silence"})[0]
    except ValueError as exc:
        baseline_errors["silence"] = str(exc)
    rng = np.random.default_rng(int(options.get("seed", 42)))
    with torch.no_grad():
        output = float(forward(mel)[0])

    def changed_prediction(indices, baseline):
        sample = mel.clone()
        idx = torch.as_tensor(indices, device=mel.device, dtype=torch.long)
        sample.reshape(-1)[idx] = baseline.reshape(-1)[idx]
        with torch.no_grad():
            return float(forward(sample)[0])

    def effect(new_output, mode):
        if mode == "positive":
            return output - new_output
        if mode == "negative":
            return new_output - output
        return abs(output - new_output)

    rows = []
    total = int(valid.sum()) * values.shape[0]
    for scope, scores in scopes.items():
        scores = np.asarray(scores)
        if np.allclose(scores, scores[0]):
            rows.append({"scope": scope, "status": "undefined", "reason": "constant_patch_importance"})
            continue
        orders = {"top": np.argsort(-scores, kind="stable"),
                  "low": np.argsort(scores, kind="stable")}
        for fraction in fractions:
            cells = max(1, int(round(total * fraction)))
            selected = {name: np.concatenate([patches[i] for i in order])[:cells]
                        for name, order in orders.items()}
            random_indices = [np.concatenate([patches[i] for i in rng.permutation(len(patches))])[:cells]
                              for _ in range(repeats)]
            # Every control uses exactly the same number of valid Mel cells.
            for baseline_name, baseline in baselines.items():
                random_effects = [effect(changed_prediction(index, baseline), scope)
                                  for index in random_indices]
                rows.append({"scope": scope, "status": "completed", "fraction": float(fraction),
                             "masked_cells": cells, "valid_cells": total, "baseline": baseline_name,
                             "top_effect": effect(changed_prediction(selected["top"], baseline), scope),
                             "low_effect": effect(changed_prediction(selected["low"], baseline), scope),
                             "random_mean": float(np.mean(random_effects)),
                             "random_std": float(np.std(random_effects)),
                             "random_effects": random_effects})
    return {"status": "completed", "rows": rows, "baseline_errors": baseline_errors,
            "patch_mel_bins": frequency_width, "patch_frames": time_width,
            "boundary_policy": "truncate_last_patch_to_match_valid_cell_count",
            "random_repeats": repeats, "unit": "log_listens",
            "scope": "input_space_masking_with_other_branches_fixed"}


def _map_comparison(original, changed, valid):
    x = np.asarray(original, dtype=np.float64)[:, valid].reshape(-1)
    y = np.asarray(changed, dtype=np.float64)[:, valid].reshape(-1)
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"status": "undefined", "reason": "constant_map"}
    n = max(1, int(round(len(x) * 0.1)))
    top_x = set(np.argsort(-np.abs(x), kind="stable")[:n])
    top_y = set(np.argsort(-np.abs(y), kind="stable")[:n])
    return {"status": "completed", "pearson": float(np.corrcoef(x, y)[0, 1]),
            "top_10_percent_overlap": len(top_x & top_y) / n}


def randomization_check(model, kind, clip, method, original, options):
    from .gradcam import explain_gradcam
    from .ig import explain_ig

    if not hasattr(model, "head"):
        return {"status": "unsupported", "reason": "model_has_no_regression_head"}
    copied = deepcopy(model)
    device = next(copied.parameters()).device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    results = {}
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(options.get("seed", 42)))
        for layer in copied.head.modules():
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for stage in ("head", "head_and_convolutions"):
            if stage == "head_and_convolutions":
                for layer in copied.audio_encoder.modules():
                    if isinstance(layer, (nn.Conv2d, nn.BatchNorm2d)):
                        layer.reset_parameters()
            copied.eval()
            changed = (explain_gradcam(copied, kind, clip, options) if method == "gradcam"
                       else explain_ig(copied, kind, clip, options))
            results[stage] = _map_comparison(original["values"], changed["values"],
                                             np.asarray(clip.valid_frame_mask, dtype=bool))
            results[stage]["output_value"] = changed["output_value"]
            if method == "ig":
                results[stage]["ig_converged"] = changed["converged"]
    return {"status": "completed", "comparisons": results}


def validate_audio(model, kind, clip, method, attribution, options):
    results = {}
    checks = {"deletion": lambda: deletion_controls(model, clip, attribution, method, options),
              "randomization": lambda: randomization_check(model, kind, clip, method, attribution, options)}
    for name, check in checks.items():
        try:
            results[name] = check()
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            results[name] = {"status": "failed", "error": str(exc)}
    return results
