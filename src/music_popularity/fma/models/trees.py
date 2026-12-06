"""The shared numeric/one-hot input contract used by tree fitting and SHAP."""

import numpy as np


def tree_input(x_num, genre_ids, n_genres, include_genre=True):
    x = np.asarray(x_num, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Tree input must be a finite [B, features] matrix")
    g = np.asarray(genre_ids)
    if g.ndim == 0:
        g = g[None]
    if g.shape != (len(x),) or not np.issubdtype(g.dtype, np.integer):
        raise ValueError("Genre IDs must be an integer vector matching the batch")
    if n_genres < 1 or (g < 0).any() or (g >= n_genres).any():
        raise ValueError("Genre IDs are outside the saved vocabulary")
    if not include_genre:
        return x
    return np.concatenate([x, np.eye(n_genres, dtype=np.float32)[g]], axis=1)
