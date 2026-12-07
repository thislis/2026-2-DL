"""Controlled T148 LightGBM comparisons with pre-release, as-of artist history."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from lightgbm import early_stopping

from music_popularity.fma.artist_history import history_features
from music_popularity.fma.common import file_hash
from music_popularity.fma.models.trees import tree_input
from music_popularity.fma.performance import count_metrics
from music_popularity.fma.training import ProcessedDataset, _tree_model


def run(args, out):
    data = ProcessedDataset(args.data)
    catalog_path = args.metadata / "raw_tracks.csv"
    albums_path = args.metadata / "raw_albums.csv"
    catalog = pd.read_csv(catalog_path, usecols=["track_id", "artist_id", "album_id", "track_date_created"])
    albums = pd.read_csv(albums_path, usecols=["album_id", "album_date_released"])
    catalog = catalog.merge(albums, on="album_id", how="left", validate="many_to_one")
    snapshots = pd.read_csv(args.snapshots) if args.snapshots else None
    history = history_features(data.manifest.track_id, catalog, snapshots)
    warm = (history.prior_tracks > 0).to_numpy()
    observed = history.prior_listens.notna().to_numpy()
    count_features = np.log1p(history[["prior_tracks"]].to_numpy())
    listen_features = np.log1p(history[["prior_tracks", "prior_listens"]].to_numpy())
    history.assign(split=data.manifest.split).to_csv(out / "history.csv", index=False)
    config = dict(kind="lightgbm", num_leaves=15, min_child_samples=50,
                  n_estimators=1000, learning_rate=0.05, n_jobs=4)
    manifest = args.data / "manifest.parquet"
    protocol = {
        "catalog_sha256": file_hash(catalog_path), "albums_sha256": file_hash(albums_path),
        "manifest_sha256": file_hash(manifest),
        "schema_sha256": file_hash(args.data / "feature_schema.json"),
        "snapshots_sha256": file_hash(args.snapshots) if args.snapshots else None,
        "cutoff": "strict UTC day before both FMA registration and album release",
        "history_columns": ["prior_tracks", "prior_listens"],
        "external_snapshot_rows": len(snapshots) if snapshots is not None else 0,
        "target": "log1p(track.listens)", "config": config,
        "patience": 50, "genre_dropout": 0.05, "selection_split": "validation",
        "seeds": [42, 2026, 3407],
    }
    train = data.indices("training")
    valid = data.indices("validation")
    test = data.indices("test")
    artists = [set(data.manifest.artist_id.iloc[idx].dropna()) for idx in (train, valid, test)]
    if any(artists[a] & artists[b] for a, b in ((0, 1), (1, 2), (0, 2))):
        raise ValueError("Expected disjoint official artist splits")
    has_catalog = warm[train].any()
    has_listens = observed[train].any()
    if args.snapshots and not has_listens:
        raise ValueError("Provided snapshots have no eligible pre-release observations for training")
    metrics = []
    predictions = []
    audio = tree_input(data.numeric, data.genres, data.n_genres)
    for seed in protocol["seeds"]:
        genre = data.genres.copy()
        dropped = np.random.default_rng(seed).random(len(train)) < protocol["genre_dropout"]
        genre[train[dropped]] = 0
        train_audio = tree_input(data.numeric[train], genre[train], data.n_genres)
        fits = [("base", None, np.ones(len(history), dtype=bool))]
        if has_catalog:
            fits.append(("catalog", count_features, warm))
        if has_listens:
            fits.append(("catalog_listens", listen_features, observed))
        previous = None
        for name, features, eligible in fits:
            x = audio if features is None else np.column_stack([audio, features])
            x_train = train_audio if features is None else np.column_stack([train_audio, features[train]])
            model = _tree_model(config, seed)
            model.fit(x_train, data.targets[train], eval_set=[(x[valid], data.targets[valid])],
                      callbacks=[early_stopping(protocol["patience"], verbose=False)])
            joblib.dump(model, out / f"{name}-s{seed}.joblib")
            next_predictions = {}
            for split, idx in (("validation", valid), ("test", test)):
                log_pred = model.booster_.predict(x[idx], num_iteration=model.best_iteration_, num_threads=4)
                pred = np.maximum(0, np.expm1(log_pred))
                if previous is not None:
                    pred = np.where(eligible[idx], pred, previous[split])
                next_predictions[split] = pred
                rows = data.manifest.iloc[idx]
                predictions.append(rows[["track_id", "artist_id", "split", "listens"]].assign(
                    seed=seed, model=name, predicted_count=pred))
                groups = {"all": np.ones(len(idx), dtype=bool), "catalog_known": warm[idx],
                          "no_known_catalog": ~warm[idx], "listens_observed": observed[idx],
                          "no_listens_observed": ~observed[idx]}
                for group, mask in groups.items():
                    if mask.any():
                        scores = count_metrics(rows.track_id.to_numpy()[mask], rows.listens.to_numpy()[mask], pred[mask])
                        metrics.append(dict(seed=seed, model=name, split=split, group=group, **scores))
            previous = next_predictions
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False)
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fma-medium-v1"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/fma/fma_metadata"))
    parser.add_argument("--snapshots", type=Path, help="CSV with artist_id, observed_at, prior_listens")
    parser.add_argument("--output", type=Path, default=Path("runs/improve-performance/artist-history"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists. Choose a fresh --output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "experiment"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.output)
    print(args.output / "metrics.csv")


if __name__ == "__main__":
    main()
