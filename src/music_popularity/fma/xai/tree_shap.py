"""TreeSHAP explains the fitted tree model, never the fusion surrogate."""

import numpy as np

from ..models.trees import tree_input
from .common import background_hash


def explain_tree(model, clip, background, options):
    import shap

    n_genres = int(background["n_genres"])
    include_genre = bool(options.get("include_genre", background.get("include_genre", True)))
    count = int(options.get("tree_background", 200))
    if count < 1:
        raise ValueError("tree_background must be positive")
    bg_x = np.asarray(background["x_num"])[:count]
    bg_g = np.asarray(background["genre_id"])[:count]
    if len(bg_x) == 0:
        raise ValueError("TreeSHAP needs train background rows")
    actual = tree_input(clip.x_num, int(clip.genre_id), n_genres, include_genre)
    bg = tree_input(bg_x, bg_g, n_genres, include_genre)
    # Passing an explicit masker avoids SHAP's automatic 100-row subsampling.
    masker = shap.maskers.Independent(bg, max_samples=len(bg))
    explainer = shap.TreeExplainer(model, data=masker, feature_perturbation="interventional",
                                  model_output="raw")
    explanation = explainer(actual, check_additivity=True)
    raw = np.asarray(explanation.values, dtype=np.float64).reshape(-1)
    if raw.shape != (actual.shape[1],) or not np.isfinite(raw).all():
        raise ValueError("Expected one finite regression SHAP value per input column")
    n_features = len(np.asarray(clip.x_num))
    names = list(background.get("feature_names", [f"feature_{i}" for i in range(n_features)]))
    if len(names) != n_features:
        raise ValueError("Feature name count does not match numeric inputs")
    values = raw[:n_features]
    if include_genre:
        values = np.append(values, raw[n_features:].sum())
        names.append("genre")
    base = float(np.asarray(explanation.base_values).reshape(-1)[0])
    output = float(model.predict(actual)[0])
    delta = float(values.sum() + base - output)
    tolerance = max(1e-5, 1e-5 * abs(output))
    return {"status": "completed", "values": values, "raw_values": raw,
            "feature_names": names, "base_value": base, "output_value": output,
            "attribution_sum": float(values.sum()), "delta": delta,
            "converged": abs(delta) <= tolerance, "background_size": len(bg),
            "background_hash": background_hash(bg, context={"feature_names": names,
                                                              "include_genre": include_genre}),
            "feature_perturbation": "interventional", "unit": "log_listens",
            "scope": "tree_model", "genre_aggregation": "signed_sum_of_one_hot_columns"}
