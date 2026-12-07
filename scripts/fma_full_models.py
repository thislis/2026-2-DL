"""Tune, freeze, train, and evaluate the FMA full-cohort model comparison.

Run from repository root with the FMA environment. A completed tuning trial or
model is reused on restart. The test command requires all final validation runs.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from music_popularity.artifacts import load_config
from music_popularity.fma.common import file_hash, object_hash
from music_popularity.fma.evaluation import (
    evaluate, genre_metrics, metric_summary, paired_artist_bootstrap,
)
from music_popularity.fma.models.trees import tree_input
from music_popularity.fma.training import (
    ProcessedDataset, _fit_neural, _settings, _tree_model, blend, train,
)


DATASET = "fma-medium-v1"
PREFIX = "fma-full-v1"
DATA = Path("data/processed") / DATASET
RUNS = Path("runs")
OUT = RUNS / PREFIX
SEEDS = (42, 2026, 3407)
TUNED = ("rf", "lightgbm", "ft", "cnn", "fusion")
FAMILIES = ("mean", "genre-mean", *TUNED, "ft-no-genre", "cnn-no-genre", "blend")
STAGES = ((2048, 2), (4096, 4))
METRICS = ("rmse_log", "mae_log", "r2_log", "spearman", "mae_count")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def immutable(path, expected):
    if path.exists():
        if read(path) != expected:
            raise ValueError(f"Existing experiment differs from current inputs: {path}")
    else:
        write(path, expected)


def identifier(family, seed):
    return f"{PREFIX}-{family}-s{seed}"


def model_config(family):
    return load_config(Path("configs/fma/models") / f"{family}.toml")


def candidates(family):
    base = model_config(family)
    if family == "rf":
        return [dict(base, min_samples_leaf=leaf, max_features=fraction, n_jobs=4)
                for leaf, fraction in product((2, 5, 10), (0.5, 1.0))]
    if family == "lightgbm":
        return [dict(base, num_leaves=leaves, min_child_samples=minimum, n_jobs=4)
                for leaves, minimum in product((15, 31, 63), (20, 50))]
    grid = []
    for rate, dropout in product((0.5, 1.0, 2.0), (0.1, 0.2)):
        config = copy.deepcopy(base)
        config.update(dropout=dropout)
        config["training"]["learning_rate"] *= rate
        if family == "fusion":
            config["training"]["encoder_learning_rate"] *= rate
        grid.append(config)
    return grid


def protocol(device):
    marker = DATA / "features-complete.json"
    if not marker.is_file():
        raise ValueError("Complete full-cohort feature extraction first")
    return {
        "schema": 1, "dataset": DATASET, "neural_device": device, "torch_version": str(torch.__version__),
        "manifest_sha256": file_hash(DATA / "manifest.parquet"),
        "features_complete_sha256": file_hash(marker), "seeds": list(SEEDS),
        "grid": {family: candidates(family) for family in TUNED},
        "fixed_baselines": {family: model_config(family) for family in ("mean", "genre-mean")},
        "neural_stages": [list(stage) for stage in STAGES],
        "validation": "all official validation rows; RMSE-log; ties by ascending grid index",
        "stage_one_finalists": 2, "tuning_seed": 42,
        "neural_sampling": "fixed nested stratified samples from official training by genre",
        "genre_ablation": "chosen endpoint configuration with include_genre=False",
    }


def sampled_indices(data):
    train_indices = data.indices("training")
    big, _ = train_test_split(train_indices, train_size=STAGES[1][0], random_state=42,
                              stratify=data.genres[train_indices])
    small, _ = train_test_split(big, train_size=STAGES[0][0], random_state=42,
                                stratify=data.genres[big])
    return [np.sort(small), np.sort(big)]


def dropout_genres(data, indices, prob):
    genres = data.genres.copy()
    rng = np.random.default_rng(42)
    dropped = indices[rng.random(len(indices)) < prob]
    if prob > 0 and not len(dropped):
        dropped = rng.choice(indices, 1)
    genres[dropped] = 0
    return genres


def trial(data, family, config, indices, epochs, device, checkpoint):
    architecture, fit = _settings(config)
    val = data.indices("validation")
    genres = dropout_genres(data, indices, fit["genre_dropout"])
    random.seed(42)
    np.random.seed(42)
    if family in {"rf", "lightgbm"}:
        model = _tree_model(architecture, 42)
        x = tree_input(data.numeric[indices], genres[indices], data.n_genres)
        xv = tree_input(data.numeric[val], data.genres[val], data.n_genres)
        kwargs = {}
        if family == "lightgbm":
            from lightgbm import early_stopping
            kwargs = {"eval_set": [(xv, data.targets[val])],
                      "callbacks": [early_stopping(fit["patience"], verbose=False)]}
        model.fit(x, data.targets[indices], **kwargs)
        return metric_summary(data.targets[val], model.predict(xv))["rmse_log"]
    fit.update(epochs=epochs)
    ft_id = cnn_id = None
    if family == "fusion":
        # Both budget levels exercise head-only and encoder fine tuning.
        fit["freeze_epochs"] = min(fit["freeze_epochs"], epochs - 1)
        ft_id, cnn_id = identifier("ft", 42), identifier("cnn", 42)
    _, history, _ = _fit_neural(architecture, fit, data, indices, val, genres, 42, device, ft_id, cnn_id,
                                checkpoint=checkpoint)
    return min(row["validation_rmse_log"] for row in history)


def tune_family(data, family, policy, device):
    grid = policy["grid"][family]
    if family in {"rf", "lightgbm"}:
        budgets = [(data.indices("training"), 0)]
    else:
        budgets = list(zip(sampled_indices(data), [epochs for _, epochs in STAGES]))
    indices = range(len(grid))
    for stage, (subset, epochs) in enumerate(budgets, start=1):
        scores = []
        subset_digest = object_hash(data.manifest.iloc[subset].track_id.astype(int).tolist())
        for number in indices:
            path = OUT / "trials" / f"{family}-r{stage}-{number}.json"
            expected = {"protocol_sha256": object_hash(policy), "family": family, "candidate": number,
                        "config": grid[number], "stage": stage, "epochs": epochs, "n_training": len(subset),
                        "n_validation": len(data.indices("validation")), "training_ids_sha256": subset_digest}
            if family == "fusion":
                expected["encoder_hashes"] = {kind: file_hash(RUNS / identifier(kind, 42) / "model.pt")
                                              for kind in ("ft", "cnn")}
            if path.is_file():
                record = read(path)
                if any(record.get(key) != value for key, value in expected.items()):
                    raise ValueError(f"Incompatible trial {path}")
                score = record["validation_rmse_log"]
            else:
                print(f"tune {family} stage={stage} candidate={number} n={len(subset)} epochs={epochs}", flush=True)
                started = time.perf_counter()
                checkpoint = path.with_suffix(".pt")
                score = trial(data, family, grid[number], subset, epochs, device, checkpoint)
                write(path, {**expected, "validation_rmse_log": score, "wall_seconds": time.perf_counter()-started})
                checkpoint.unlink(missing_ok=True)
            scores.append((score, number))
        scores.sort()
        indices = [number for _, number in scores[:2]]
    score, winner = scores[0]
    selected = {"candidate": winner, "config": grid[winner], "validation_rmse_log": score}
    immutable(OUT / "selected" / f"{family}.json", selected)
    return selected["config"]


def prepare_run(family, config, seed, device, policy):
    run = identifier(family, seed)
    directory = RUNS / run
    ft_id = cnn_id = None
    if family == "fusion":
        ft_id, cnn_id = identifier("ft", seed), identifier("cnn", seed)
    run_device = device if config["kind"] in {"ft", "cnn", "fusion"} else "cpu"
    if directory.exists():
        metadata, saved = read(directory / "metadata.json"), read(directory / "model_config.json")
        architecture, fit = _settings(config)
        architecture["n_genres"] = len(read(DATA / "genre_vocab.json"))
        if (metadata["dataset_sha256"] != policy["manifest_sha256"] or metadata["seed"] != seed or
                metadata["training"] != fit or metadata["device"] != run_device or saved != architecture or
                (metadata["init_ft_run"], metadata["init_cnn_run"]) != (ft_id, cnn_id)):
            raise ValueError(f"Incompatible existing run {run}")
        for name, checksum in metadata["resource_hashes"].items():
            if file_hash(DATA / name) != checksum:
                raise ValueError(f"Updated preprocessing for {run}: {name}")
        weight_name = "model.pt" if architecture["kind"] in {"ft","cnn","fusion"} else "model.joblib"
        if not (directory / weight_name).is_file():
            raise ValueError(f"Missing saved model for {run}")
        print(f"reuse {run}", flush=True)
        return
    print(f"train {run}", flush=True)
    train(config, DATASET, run, seed=seed, device=run_device,
          init_ft_run=ft_id, init_cnn_run=cnn_id)


def tune(policy, device):
    data = ProcessedDataset(DATA)
    selected = {}
    for family in TUNED:
        if family == "fusion":
            for source in ("ft", "cnn"):
                prepare_run(source, selected[source], 42, device, policy)
        selected[family] = tune_family(data, family, policy, device)
    for source in ("ft","cnn"):
        selected[f"{source}-no-genre"] = dict(selected[source], include_genre=False)
    selected.update(policy["fixed_baselines"])
    frozen = {"protocol_sha256": object_hash(policy), "configs": selected, "seeds": list(SEEDS),
              "blend": "per seed validation-only FT weight grid 0.0 to 1.0, step 0.1"}
    immutable(OUT / "frozen.json", frozen)
    print(f"Frozen settings: {OUT / 'frozen.json'}", flush=True)


def final_training(policy, device):
    frozen = read(OUT / "frozen.json")
    if frozen["protocol_sha256"] != object_hash(policy):
        raise ValueError("Different frozen experiment")
    mapping = {family: {} for family in FAMILIES}
    for seed in SEEDS:
        for family in FAMILIES:
            run = identifier(family, seed)
            if family == "blend":
                ft, cnn = identifier("ft", seed), identifier("cnn", seed)
                if (RUNS / run).exists():
                    config = read(RUNS / run / "model_config.json")
                    metadata = read(RUNS / run / "metadata.json")
                    if ((config["ft_run"],config["cnn_run"]) != (ft, cnn) or metadata["seed"] != seed or
                            metadata["dataset_sha256"] != policy["manifest_sha256"]):
                        raise ValueError(f"Incompatible existing run {run}")
                else:
                    blend(ft, cnn, run, device=device)
            else:
                prepare_run(family, frozen["configs"][family], seed, device, policy)
            if family == "fusion" and seed == 42:
                from music_popularity.fma.inference.bundle import export_bundle
                output = RUNS / run / "bundle"
                if not output.is_dir():
                    export_bundle(run, output)
            mapping[family][str(seed)] = run
    immutable(OUT / "final-runs.json", {"runs": mapping, "frozen_sha256": file_hash(OUT / "frozen.json")})
    print(f"Final run list: {OUT / 'final-runs.json'}", flush=True)


def input_description(family):
    if family == "mean":
        return "training log-target mean"
    if family == "genre-mean":
        return "genre"
    if family.startswith("cnn"):
        return "log-Mel" + ("" if family.endswith("no-genre") else " + genre")
    if family in {"blend", "fusion"}:
        return "log-Mel + T148 + genre"
    return "T148" + ("" if family.endswith("no-genre") else " + genre")


def test(policy, device):
    records = read(OUT / "final-runs.json")
    if (records["frozen_sha256"] != file_hash(OUT / "frozen.json") or
            read(OUT / "frozen.json")["protocol_sha256"] != object_hash(policy)):
        raise ValueError("Frozen run list has changed")
    reference = None
    overall, grouped = [], []
    predictions = {}
    expected = pd.read_parquet(DATA / "manifest.parquet", columns=["track_id","split","genre","log_listens"])
    expected = expected.loc[expected.split.eq("test")].sort_values("track_id").reset_index(drop=True)
    for family, run_map in records["runs"].items():
        predictions[family] = []
        for seed in SEEDS:
            run = run_map[str(seed)]
            directory = RUNS / run
            complete = OUT / "evaluated" / f"{run}.json"
            if not complete.is_file():
                metrics = evaluate(run=run, split="test", device=device,
                                   batch_size=128 if family.startswith("ft") else 16)
                # The single-run evaluator's legacy label assumes T148 for all models.
                metrics["input_feature_set"] = input_description(family)
                if family not in {"rf","lightgbm","ft","ft-no-genre","blend","fusion"}:
                    metrics["input_columns"] = []
                metrics["input_columns_scope"] = "numeric T148 columns only when consumed"
                write(directory / "metrics-test.json", metrics)
                write(complete, {"run_id": run, "predictions_sha256": file_hash(directory / "predictions-test.csv")})
            elif file_hash(directory / "predictions-test.csv") != read(complete)["predictions_sha256"]:
                raise ValueError(f"Changed test predictions: {run}")
            frame = pd.read_csv(directory / "predictions-test.csv").sort_values("track_id").reset_index(drop=True)
            if (not expected.track_id.equals(frame.track_id) or not expected.genre.equals(frame.genre) or
                    not np.allclose(expected.log_listens, frame.actual_log_listens, atol=1e-12, rtol=0)):
                raise ValueError(f"Test split mismatch: {run}")
            if reference is None:
                reference = frame
            elif not reference.artist_group.equals(frame.artist_group):
                raise ValueError(f"Artist groups mismatch: {run}")
            metrics = metric_summary(frame.actual_log_listens, frame.predicted_log_listens)
            genres = genre_metrics(frame)
            overall.append({"family": family, "seed": seed, "run_id": run, "input": input_description(family),
                            "n_artists": frame.artist_group.nunique(), "macro_genre_mae_log": genres.mae_log.mean(), **metrics})
            grouped.append(genres.assign(family=family, seed=seed, run_id=run))
            predictions[family].append(frame.predicted_log_listens.to_numpy())
    out = OUT / "test"
    out.mkdir(exist_ok=True)
    scores = pd.DataFrame(overall)
    scores.to_csv(out / "metrics.csv", index=False)
    genres = pd.concat(grouped, ignore_index=True)
    genres.to_csv(out / "metrics-by-genre.csv", index=False)
    for table, keys, filename in ((scores, ["family"], "seed-summary.csv"),
                                  (genres, ["family","genre"], "seed-summary-by-genre.csv")):
        summary = table.groupby(keys)[list(METRICS)].agg(["mean","std","count"])
        summary.columns = ["_".join(pair) for pair in summary.columns]
        summary.to_csv(out / filename)
    pairs = []
    for a,b in combinations(FAMILIES, 2):
        ci = paired_artist_bootstrap(reference.actual_log_listens, predictions[a], predictions[b],
                                     reference.artist_group, repeats=1000, seed=42)
        pairs.append({"model_a": a, "model_b": b, **ci})
    write(out / "paired-artist-bootstrap.json", pairs)
    write(out / "complete.json", {"runs": len(overall), "test_tracks": len(reference), "model_pairs": len(pairs),
                                  "frozen_sha256": records["frozen_sha256"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["tune","train","test"])
    parser.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    policy = protocol(args.device)
    immutable(OUT / "protocol.json", policy)
    {"tune": tune, "train": final_training, "test": test}[args.phase](policy, args.device)


if __name__ == "__main__":
    main()
