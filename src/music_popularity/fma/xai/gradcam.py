"""Positive Grad-CAM for a scalar regression output."""

import numpy as np
import torch
from torch.nn import functional as F

from .common import tensors, fixed_audio_forward, finite_scalar


def explain_gradcam(model, kind, clip, options):
    from captum.attr import LayerGradCam

    mel, numeric, genre, mask = tensors(model, clip)
    mel.requires_grad_(True)
    forward = fixed_audio_forward(model, numeric, genre, mask)
    layer = model.gradcam_layer
    # Captum installs/removes its layer hooks within attribute(), including on
    # exceptions. Keeping the object local avoids stale hooks across requests.
    coarse = LayerGradCam(forward, layer).attribute(mel, relu_attributions=True)
    if not torch.isfinite(coarse).all():
        raise ValueError("Non-finite Grad-CAM map")
    values = F.interpolate(coarse, size=mel.shape[-2:], mode="bilinear", align_corners=False)
    values = values[0, 0] * mask[0][None, :]
    array = values.detach().cpu().numpy()
    raw = coarse[0, 0].detach().cpu().numpy()
    maximum = float(array.max())
    display = array / maximum if maximum > 0 else np.zeros_like(array)
    module_path = next((name for name, module in model.named_modules() if module is layer), "unknown")
    return {"status": "completed", "values": array, "raw_values": raw,
            "display_values": display, "output_value": finite_scalar(forward(mel)[0].detach()),
            "positive_only": True, "all_zero": maximum == 0, "coarse_shape": list(raw.shape),
            "hook_layer": module_path, "unit": "relative_activation", "target_unit": "log_listens",
            "scope": "audio_given_fixed_tabular" if kind == "fusion" else "audio_given_fixed_genre"}
