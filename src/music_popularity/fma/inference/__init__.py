"""Portable prediction bundles and the shared CLI/GUI inference service."""

from .bundle import export_bundle, load_bundle, validate_bundle
from .service import explain_clip, predict_clip, prepare_clip

__all__ = ["export_bundle", "load_bundle", "validate_bundle", "prepare_clip", "predict_clip", "explain_clip"]
