"""Signed integrated gradients with explicit baselines and numerical checks."""

import numpy as np
import torch

from .common import tensors, fixed_audio_forward, baseline_tensor, finite_scalar


def explain_ig(model, kind, clip, options):
    from captum.attr import IntegratedGradients

    mel, numeric, genre, mask = tensors(model, clip)
    baseline, baseline_name = baseline_tensor(clip, mel, options)
    forward = fixed_audio_forward(model, numeric, genre, mask)
    steps = int(options.get("ig_steps", 64))
    max_steps = int(options.get("ig_max_steps", 256))
    internal_batch = int(options.get("internal_batch_size", 4))
    if steps < 2 or max_steps < steps or internal_batch < 1:
        raise ValueError("IG needs 2 <= steps <= max_steps and positive internal_batch_size")
    with torch.no_grad():
        output = finite_scalar(forward(mel)[0])
        base = finite_scalar(forward(baseline)[0], "baseline output")
    difference = output - base
    tolerance = max(0.01, 0.01 * abs(difference))
    attempts = []
    while True:
        attr, delta = IntegratedGradients(forward).attribute(
            mel, baselines=baseline, n_steps=steps, method="gausslegendre",
            internal_batch_size=internal_batch, return_convergence_delta=True,
        )
        if not torch.isfinite(attr).all():
            raise ValueError("Non-finite IG attribution")
        delta_value = finite_scalar(delta[0], "IG convergence delta")
        attempts.append({"steps": steps, "delta": delta_value})
        if abs(delta_value) <= tolerance or steps >= max_steps:
            break
        steps = min(steps * 2, max_steps)
    values = attr[0, 0].detach().cpu().numpy()
    values[:, ~np.asarray(clip.valid_frame_mask, dtype=bool)] = 0
    delta_value = float(values.sum(dtype=np.float64) - difference)
    absolute = np.abs(values)
    return {"status": "completed", "values": values, "absolute_values": absolute,
            "base_value": base, "output_value": output, "output_difference": difference,
            "attribution_sum": float(values.sum(dtype=np.float64)), "delta": delta_value,
            "relative_delta": abs(delta_value) / max(abs(difference), 1e-8),
            "converged": abs(delta_value) <= tolerance, "tolerance": tolerance,
            "baseline": baseline_name, "steps": steps, "attempts": attempts,
            "time_signed": values.sum(axis=0), "time_absolute": absolute.sum(axis=0),
            "frequency_absolute": absolute.sum(axis=1), "unit": "log_listens",
            "scope": "audio_given_fixed_tabular" if kind == "fusion" else "audio_given_fixed_genre"}
