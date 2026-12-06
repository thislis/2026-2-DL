"""Global and genre TreeSHAP summaries with explicit grouping semantics.

Input records have track_id, genre and result (the explain_clip envelope).
Returned DataFrames can be saved as UTF-8 CSVs. Conditional fusion Shapley
values are retained as local rows, never silently mixed with TreeSHAP globals.
"""

import numpy as np
import pandas as pd


def aggregate(results, schema):
    names = list(schema["names"])
    groups = {str(name): list(indices) for name, indices in schema["groups"].items()}
    if len(set(names)) != len(names):
        raise ValueError("Feature names must be unique for SHAP aggregation")
    if sorted(index for indices in groups.values() for index in indices) != list(range(len(names))):
        raise ValueError("Feature groups must partition the schema for SHAP aggregation")
    local_features, local_groups, conditional, diagnostics = [], [], [], []
    accepted_context = None
    seen = set()
    for record in results:
        track_id, genre = record["track_id"], str(record["genre"])
        envelope = record["result"]
        model_hash = envelope.get("model_hash")
        if not model_hash:
            raise ValueError("A model_hash is required to aggregate explanations")
        for method, explanation in envelope["methods"].items():
            identity = (str(track_id), method)
            if identity in seen:
                raise ValueError(f"Duplicate explanation for track {track_id}: {method}")
            seen.add(identity)
            diagnostic = {"track_id": track_id, "genre": genre, "method": method,
                          "model_hash": model_hash, "status": explanation.get("status", "missing"),
                          "included_in_global": False, "reason": ""}
            diagnostics.append(diagnostic)
            if explanation.get("status") != "completed":
                diagnostic["reason"] = explanation.get("error", "method_not_completed")
                continue
            if method not in ("tree-shap", "group-shap"):
                diagnostic["reason"] = "audio_maps_have_different_input_axes"
                continue
            if not explanation.get("converged", False):
                diagnostic["reason"] = "additivity_check_not_passed"
                continue
            values = np.asarray(explanation["values"], dtype=np.float64)
            feature_names = list(explanation["feature_names"])
            if values.ndim != 1 or len(values) != len(feature_names) or not np.isfinite(values).all():
                raise ValueError(f"Invalid SHAP values for track {track_id}")
            bg_hash = explanation.get("background_hash")
            if not bg_hash:
                raise ValueError("Saved background_hash is required; recalculate older explanations")
            if method == "group-shap":
                diagnostic["reason"] = "group_players_retained_separately_with_their_own_baselines"
                for name, value in zip(feature_names, values):
                    conditional.append({"track_id": track_id, "genre": genre, "group": name,
                                        "signed_shap": float(value), "model_hash": model_hash,
                                        "background_hash": bg_hash, "base_value": explanation["base_value"],
                                        "output_value": explanation["output_value"],
                                        "scope": explanation.get("scope", "group_shapley"),
                                        "unit": "log_listens"})
                continue
            include_genre = feature_names == names + ["genre"]
            if not include_genre and feature_names != names:
                raise ValueError("TreeSHAP feature order differs from saved schema")
            context = (model_hash, bg_hash, tuple(feature_names), explanation.get("feature_perturbation"))
            if accepted_context is None:
                accepted_context = context
            elif context != accepted_context:
                raise ValueError("Do not mix model, background or feature contexts in global SHAP summaries")
            diagnostic["included_in_global"] = True
            for name, value in zip(feature_names, values):
                local_features.append({"track_id": track_id, "genre": genre, "feature": name,
                                       "signed_shap": float(value), "absolute_shap": abs(float(value))})
            active_groups = {**groups, **({"genre": [len(names)]} if include_genre else {})}
            for name, indices in active_groups.items():
                signed = float(values[indices].sum())
                local_groups.append({"track_id": track_id, "genre": genre, "group": name,
                                     "n_features": len(indices), "signed_shap": signed,
                                     "absolute_signed_sum": abs(signed),
                                     "sum_absolute_shap": float(np.abs(values[indices]).sum())})

    feature_frame = pd.DataFrame(local_features, columns=["track_id", "genre", "feature", "signed_shap", "absolute_shap"])
    group_frame = pd.DataFrame(local_groups, columns=["track_id", "genre", "group", "n_features", "signed_shap",
                                                     "absolute_signed_sum", "sum_absolute_shap"])

    def feature_summary(by_genre):
        keys = (["genre"] if by_genre else []) + ["feature"]
        if feature_frame.empty:
            return pd.DataFrame(columns=keys + ["mean_abs_shap", "mean_signed_shap", "n_tracks"])
        return feature_frame.groupby(keys, sort=True).agg(
            mean_abs_shap=("absolute_shap", "mean"), mean_signed_shap=("signed_shap", "mean"),
            n_tracks=("track_id", "nunique")).reset_index()

    def group_summary(by_genre):
        keys = (["genre"] if by_genre else []) + ["group"]
        columns = keys + ["n_features", "total_mean_abs_shap", "mean_abs_shap_per_feature",
                          "mean_abs_group_signed_sum", "mean_group_signed_shap", "n_tracks"]
        if group_frame.empty:
            return pd.DataFrame(columns=columns)
        summary = group_frame.groupby(keys, sort=True).agg(
            n_features=("n_features", "first"), total_mean_abs_shap=("sum_absolute_shap", "mean"),
            mean_abs_group_signed_sum=("absolute_signed_sum", "mean"),
            mean_group_signed_shap=("signed_shap", "mean"), n_tracks=("track_id", "nunique")).reset_index()
        summary["mean_abs_shap_per_feature"] = summary.total_mean_abs_shap / summary.n_features
        return summary[columns]

    tables = {"global_features": feature_summary(False), "genre_features": feature_summary(True),
              "global_groups": group_summary(False), "genre_groups": group_summary(True),
              "local_groups": group_frame,
              "conditional_group_local": pd.DataFrame(conditional, columns=["track_id", "genre", "group",
                  "signed_shap", "model_hash", "background_hash", "base_value", "output_value", "scope", "unit"]),
              "diagnostics": pd.DataFrame(diagnostics, columns=["track_id", "genre", "method", "model_hash",
                                                                 "status", "included_in_global", "reason"])}
    for name in ("genre_features", "genre_groups"):
        tables[name]["exploratory_small_sample"] = tables[name]["n_tracks"] < 50
    context_info = (dict(model_hash=accepted_context[0], background_hash=accepted_context[1],
                         feature_perturbation=accepted_context[3]) if accepted_context else {})
    for name in ("global_features", "genre_features", "global_groups", "genre_groups", "local_groups"):
        for key, value in context_info.items():
            tables[name][key] = value
        tables[name]["unit"] = "log_listens"
    metadata = {"unit": "log_listens", "tree_context": context_info,
                "n_input_records": len(results), "n_tree_tracks": int(feature_frame.track_id.nunique()),
                "global_aggregation": "unweighted_mean_over_selected_explanation_tracks",
                "group_semantics": {"local": "signed sum of member feature SHAP values",
                    "global_total": "sum of member mean absolute SHAP, not abs of signed group sum",
                    "global_per_feature": "global total divided by number of original input variables"},
                "warnings": ["Selected explanation tracks need not represent dataset genre proportions.",
                             "Post-hoc grouped TreeSHAP sums are not recomputed group-player Shapley values.",
                             "Group-player Shapley rows have separate baselines; fusion fixes a different audio input for each track.",
                             "Attribution magnitudes describe model behavior, not causal popularity effects."]}
    return {"tables": tables, "metadata": metadata}
