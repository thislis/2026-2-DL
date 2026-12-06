"""Per-model explanation dispatcher with independent method failure reporting."""

from time import perf_counter


def supported_methods(kind):
    return {"rf": ["tree-shap"], "lightgbm": ["tree-shap"],
            "ft": ["group-shap"], "cnn": ["gradcam", "ig"],
            "fusion": ["group-shap", "gradcam", "ig"]}.get(kind, [])


def explain(model, kind, clip, background, methods, options=None):
    options = dict(options or {})
    results = {}
    if isinstance(methods, str):
        methods = [methods]
    for method in dict.fromkeys(methods):
        start = perf_counter()
        try:
            if method not in supported_methods(kind):
                raise ValueError(f"{method} is not supported for model {kind}")
            if method == "tree-shap":
                from .tree_shap import explain_tree
                result = explain_tree(model, clip, background, options)
            else:
                import torch
                # This context also recovers when the caller has previously
                # performed an inference_mode forward; all inputs are copied.
                with torch.inference_mode(False), torch.enable_grad():
                    model.eval()
                    model.zero_grad(set_to_none=True)
                    if method == "group-shap":
                        from .group_shap import explain_groups
                        result = explain_groups(model, kind, clip, background, options)
                    elif method == "gradcam":
                        from .gradcam import explain_gradcam
                        result = explain_gradcam(model, kind, clip, options)
                    else:
                        from .ig import explain_ig
                        result = explain_ig(model, kind, clip, options)
                    if options.get("validate") and method in ("gradcam", "ig"):
                        from .validation import validate_audio
                        result["validation"] = validate_audio(model, kind, clip, method, result, options)
            result["method"] = method
            result["seconds"] = perf_counter() - start
            results[method] = result
        except Exception as exc:
            # Libraries such as SHAP define their own Exception subclasses.
            # A failed explainer must not discard another method's result.
            results[method] = {"status": "failed", "method": method, "error": str(exc),
                               "error_type": type(exc).__name__, "seconds": perf_counter() - start}
        finally:
            if hasattr(model, "zero_grad"):
                model.zero_grad(set_to_none=True)
    return results


__all__ = ["explain", "supported_methods"]
