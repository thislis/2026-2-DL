"""Grouped permutation Shapley with a consistent row for missing groups."""

import numpy as np
import torch

from .common import tensors, background_hash


def grouped_shapley(predict, x_num, genre_id, bg_x, bg_genre, groups,
                    permutations=32, seed=42, include_genre=True):
    """Estimate grouped contributions using paired forward/reverse permutations.

    ``predict(x_num, genre_ids)`` returns a vector. Each full path starts at a
    single background row and ends at the same observed input, so endpoint
    additivity holds even for a small number of permutations.
    """
    x = np.asarray(x_num, dtype=np.float32)
    bg_x = np.asarray(bg_x, dtype=np.float32)
    bg_g = np.asarray(bg_genre, dtype=np.int64)
    if x.ndim != 1 or bg_x.ndim != 2 or bg_x.shape[1] != len(x) or len(bg_x) == 0:
        raise ValueError("Invalid grouped SHAP background shape")
    if bg_g.shape != (len(bg_x),) or permutations < 1:
        raise ValueError("Invalid background genres or permutation count")
    if not np.isfinite(x).all() or not np.isfinite(bg_x).all():
        raise ValueError("Grouped SHAP inputs must be finite")
    names, indices = list(groups), [list(v) for v in groups.values()]
    flattened = [i for group in indices for i in group]
    if sorted(flattened) != list(range(len(x))) or any(not group for group in indices):
        raise ValueError("Feature groups must be a disjoint, complete partition")
    if include_genre:
        names.append("genre")
        indices.append(None)
    n_groups = len(names)
    rng = np.random.default_rng(seed)
    base = float(np.mean(predict(bg_x, bg_g)))
    output = float(np.asarray(predict(x[None], np.array([genre_id]))).reshape(-1)[0])
    repetitions = []
    for _ in range(permutations):
        order = rng.permutation(n_groups)
        paired = []
        for path_order in (order, order[::-1]):
            path_x = [bg_x.copy()]
            path_g = [bg_g.copy()]
            for group_id in path_order:
                next_x, next_g = path_x[-1].copy(), path_g[-1].copy()
                if indices[group_id] is None:
                    next_g[:] = genre_id
                else:
                    next_x[:, indices[group_id]] = x[indices[group_id]]
                path_x.append(next_x)
                path_g.append(next_g)
            outputs = np.asarray(predict(np.concatenate(path_x), np.concatenate(path_g)), dtype=np.float64)
            outputs = outputs.reshape(n_groups + 1, len(bg_x))
            if not np.isfinite(outputs).all():
                raise ValueError("Non-finite model output during grouped SHAP")
            contributions = np.zeros(n_groups, dtype=np.float64)
            contributions[path_order] = np.diff(outputs, axis=0).mean(axis=1)
            paired.append(contributions)
        repetitions.append(np.mean(paired, axis=0))
    repetitions = np.asarray(repetitions)
    values = repetitions.mean(axis=0)
    standard_error = (repetitions.std(axis=0, ddof=1) / np.sqrt(permutations)
                      if permutations > 1 else np.zeros_like(values))
    delta = float(base + values.sum() - output)
    return {"status": "completed", "values": values, "feature_names": names,
            "group_names": names, "base_value": base, "output_value": output,
            "attribution_sum": float(values.sum()), "delta": delta,
            "converged": abs(delta) <= max(1e-5, 1e-5 * abs(output)),
            "standard_error": standard_error, "standard_error_available": permutations > 1,
            "permutations": permutations, "antithetic_paths": 2 * permutations,
            "background_size": len(bg_x), "seed": seed, "unit": "log_listens",
            "background_hash": background_hash(bg_x, bg_g, context={"groups": groups,
                                                                     "include_genre": include_genre})}


def explain_groups(model, kind, clip, background, options):
    mel, numeric, genre, mask = tensors(model, clip)
    max_background = int(options.get("max_background", 32))
    batch_size = int(options.get("batch_size", 128))
    if max_background < 1 or batch_size < 1:
        raise ValueError("Background and explanation batch sizes must be positive")
    bg_x = np.asarray(background["x_num"])[:max_background]
    bg_g = np.asarray(background["genre_id"])[:max_background]
    groups = options.get("feature_groups", background.get("feature_groups"))
    if groups is None:
        raise ValueError("Saved feature_groups are required for group SHAP")
    with torch.no_grad():
        audio_embedding = model.audio_encoder(mel, mask) if kind == "fusion" else None

    def predict(x, g):
        values = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                nx = torch.tensor(x[start:start + batch_size], device=mel.device, dtype=torch.float32)
                ng = torch.tensor(g[start:start + batch_size], device=mel.device, dtype=torch.long)
                if audio_embedding is not None:
                    y = model.forward_from_embeddings(audio_embedding.expand(len(nx), -1), nx, ng)
                else:
                    y = model(mel.expand(len(nx), -1, -1, -1), nx, ng, mask.expand(len(nx), -1))
                values.append(y.detach().cpu().numpy())
        return np.concatenate(values)

    result = grouped_shapley(predict, np.asarray(clip.x_num), int(clip.genre_id), bg_x, bg_g,
                             groups, int(options.get("permutations", 32)),
                             int(options.get("seed", 42)), bool(getattr(model, "include_genre", True)))
    result["scope"] = "tabular_given_fixed_audio" if kind == "fusion" else "tabular_model"
    return result
