"""Model factory. Import torch only when a neural model is requested."""


def build_model(config, n_genres):
    from .audio_cnn import AudioRegressor
    from .ft import TabularRegressor
    from .fusion import FusionRegressor

    config = dict(config)
    kind = config.pop("kind", None)
    saved_n_genres = config.pop("n_genres", n_genres)
    if saved_n_genres != n_genres:
        raise ValueError("Saved n_genres does not match the genre vocabulary")
    if not isinstance(n_genres, int) or n_genres < 1:
        raise ValueError("n_genres must include at least the UNK category")
    allowed = {"include_genre", "use_genre", "channels", "d_token", "n_blocks",
               "n_heads", "dropout", "genre_embedding_dim", "head_dim", "n_features"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown model settings: {sorted(unknown)}")
    if "use_genre" in config:
        if "include_genre" in config:
            raise ValueError("Specify include_genre only once")
        config["include_genre"] = config.pop("use_genre")
    constructors = {"ft": TabularRegressor, "cnn": AudioRegressor, "fusion": FusionRegressor}
    if kind not in constructors:
        raise ValueError(f"Unsupported neural model kind: {kind}")
    return constructors[kind](n_genres=n_genres, **config)


__all__ = ["build_model"]
