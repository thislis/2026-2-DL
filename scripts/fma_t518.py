"""Official FMA T518 + genre LightGBM comparison on the frozen audio cohort."""
import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from music_popularity.fma.common import file_hash, load_json, new_directory, write_json
from music_popularity.fma.evaluation import genre_metrics, metric_summary, prediction_frame
from music_popularity.fma.models.trees import tree_input


SEEDS = (42, 2026, 3407)
GRID = [(leaves, rate) for leaves in (15, 31, 63) for rate in (0.03, 0.07)]


def prepare(directory, source, destination):
    manifest_path = directory / "manifest.parquet"
    manifest = pd.read_parquet(manifest_path)
    official = load_json(directory / "provenance.json")["official_features"]
    if file_hash(source) != official["sha256"]:
        raise ValueError("Official features file differs from the source used for cohort QA")
    ids = pd.Index(manifest.track_id)
    parts = []
    for chunk in pd.read_csv(source, header=[0, 1, 2], index_col=0, chunksize=4096):
        if [list(item) for item in chunk.columns] != official["header"] or len(chunk.columns) != 518:
            raise ValueError("Official T518 columns differ from audited schema")
        parts.append(chunk.loc[chunk.index.isin(ids)].astype(np.float32))
    selected = pd.concat(parts)
    if not selected.index.is_unique or not ids.is_unique or len(ids.difference(selected.index)):
        raise ValueError("Official features do not match every track in the common cohort")
    values = selected.loc[ids].to_numpy(copy=True)
    train_mask = manifest.split.eq("training").to_numpy()
    missing = ~np.isfinite(values)
    values[missing] = np.nan
    medians = np.nanmedian(values[train_mask], axis=0)
    if not np.isfinite(medians).all():
        raise ValueError("A T518 column has no observed training values")
    values = np.where(missing, medians, values)
    genres = sorted(set(manifest.loc[train_mask, "genre"]) - {"UNK", "unknown"})
    vocabulary = {"UNK": 0, **{name: i for i, name in enumerate(genres, 1)}}
    with new_directory(destination) as out:
        np.save(out / "numeric.npy", values)
        np.save(out / "training-medians.npy", medians)
        metadata = {
            "dataset": directory.name, "dataset_sha256": file_hash(manifest_path),
            "source_sha256": official["sha256"], "columns": official["header"],
            "genre_vocab": vocabulary, "imputed_values": int(missing.sum()),
            "split_counts": manifest.split.value_counts().to_dict(), "upload_supported": False,
            "input_feature_set": "T518-official + training genre one-hot",
            "library_version": lgb.__version__,
        }
        write_json(out / "inputs.json", metadata)
    return metadata


def fit_model(train, valid, leaves, rate, seed, threads):
    return lgb.train({
        "objective": "regression", "metric": "rmse", "num_leaves": leaves,
        "learning_rate": rate, "seed": seed, "bagging_fraction": 0.9,
        "bagging_freq": 1, "feature_fraction": 0.8, "min_data_in_leaf": 20,
        "num_threads": threads, "deterministic": True, "force_col_wise": True,
        "verbosity": -1,
    }, train, num_boost_round=1000, valid_sets=[valid],
        callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])


def make_partitions(manifest, numeric, vocabulary, seed):
    train = manifest.split.eq("training").to_numpy()
    valid = manifest.split.eq("validation").to_numpy()
    genres = manifest.genre.map(vocabulary).fillna(0).to_numpy(dtype=np.int64)
    train_genres = genres[train].copy()
    train_genres[np.random.default_rng(seed).random(len(train_genres)) < 0.05] = 0
    training = lgb.Dataset(tree_input(numeric[train], train_genres, len(vocabulary)),
                           label=manifest.log_listens[train].to_numpy())
    valid_x = tree_input(numeric[valid], genres[valid], len(vocabulary))
    validation = lgb.Dataset(valid_x, label=manifest.log_listens[valid].to_numpy(), reference=training)
    return training, validation, manifest.loc[valid], valid_x


def save_predictions(out, split, model, frame, inputs, seed, metadata, threads):
    prediction = prediction_frame(frame, model.predict(inputs, num_threads=threads))
    summary = metric_summary(prediction.actual_log_listens, prediction.predicted_log_listens)
    by_genre = genre_metrics(prediction)
    summary.update(seed=seed, dataset=metadata["dataset"], dataset_sha256=metadata["dataset_sha256"],
                   split=split, input_feature_set=metadata["input_feature_set"],
                   n_artists=int(prediction.artist_group.nunique()),
                   macro_genre_mae_log=float(by_genre.mae_log.mean()))
    prediction.to_csv(out / f"predictions-{split}.csv", index=False)
    by_genre.to_csv(out / f"metrics-by-genre-{split}.csv", index=False)
    write_json(out / f"metrics-{split}.json", summary)
    return summary


def run(args):
    directory = Path("data/processed") / args.dataset
    root = Path(args.output)
    cache = root / "inputs"
    if not cache.exists():
        if args.phase == "test":
            raise ValueError("Fit the T518 models first")
        prepare(directory, Path(args.features), cache)
    metadata = load_json(cache / "inputs.json")
    manifest_path = directory / "manifest.parquet"
    if metadata["dataset_sha256"] != file_hash(manifest_path):
        raise ValueError("Inputs and requested manifest differ")
    manifest = pd.read_parquet(manifest_path)
    vocab = metadata["genre_vocab"]
    numeric = np.load(cache / "numeric.npy", mmap_mode="r")
    if args.phase == "test":
        test = manifest.loc[manifest.split.eq("test")]
        genres = test.genre.map(vocab).fillna(0).to_numpy(dtype=np.int64)
        inputs = tree_input(numeric[test.index], genres, len(vocab))
        with new_directory(root / "test") as out:
            rows = []
            for seed in SEEDS:
                model = lgb.Booster(model_file=str(root / f"s{seed}" / "model.txt"))
                target = out / f"s{seed}"
                target.mkdir()
                rows.append(save_predictions(target, "test", model, test, inputs, seed, metadata, args.threads))
            pd.DataFrame(rows).to_csv(out / "metrics-all-seeds.csv", index=False)
        return

    selection = root / "selection"
    if not selection.exists():
        training, validation, _, _ = make_partitions(manifest, numeric, vocab, 42)
        with new_directory(selection) as out:
            trials = []
            best = float("inf")
            for leaves, rate in GRID:
                model = fit_model(training, validation, leaves, rate, 42, args.threads)
                score = float(model.best_score["valid_0"]["rmse"])
                trial = dict(seed=42, num_leaves=leaves, learning_rate=rate,
                             best_iteration=model.best_iteration, validation_rmse_log=score)
                trials.append(trial)
                print(trial, flush=True)
                if score < best:
                    best = score
                    model.save_model(str(out / "s42.txt"))
                    write_json(out / "chosen.json", trial)
            pd.DataFrame(trials).to_csv(out / "candidates.csv", index=False)
    chosen = load_json(selection / "chosen.json")
    for seed in SEEDS:
        destination = root / f"s{seed}"
        if destination.exists():
            continue
        train, valid, frame, x_valid = make_partitions(manifest, numeric, vocab, seed)
        if seed == 42:
            model = lgb.Booster(model_file=str(selection / "s42.txt"))
        else:
            model = fit_model(train, valid, chosen["num_leaves"], chosen["learning_rate"], seed, args.threads)
        with new_directory(destination) as out:
            model.save_model(str(out / "model.txt"))
            summary = save_predictions(out, "validation", model, frame, x_valid, seed, metadata, args.threads)
            write_json(out / "model-config.json", {
                "seed": seed, "num_leaves": chosen["num_leaves"], "learning_rate": chosen["learning_rate"],
                "trees": model.current_iteration(), "selection_split": "validation",
                "genre_dropout": 0.05, "threads": args.threads,
            })
            print(f"Seed {seed}: validation RMSE-log {summary['rmse_log']:.6f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "test"])
    parser.add_argument("--dataset", default="fma-medium-v1")
    parser.add_argument("--features", default="data/raw/fma/fma_metadata/features.csv")
    parser.add_argument("--output", default="runs/fma-t518-official-v1")
    parser.add_argument("--threads", type=int, default=2)
    run(parser.parse_args())
