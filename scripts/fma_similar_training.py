"""Train residual count predictors with FMA train-catalog neighbor statistics."""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fma_loss_comparison import DATASET, embeddings, seed_run
from fma_similar_neighbors import build as build_neighbors
from music_popularity.artifacts import new_directory, write_json
from music_popularity.fma.common import file_hash
from music_popularity.fma.similar_model import STAT_COLUMNS, build_count_head, neighbor_normalization, positive_target_mape
from music_popularity.fma.training import ProcessedDataset


STUDY = Path("runs/fma-similar-tracks")
SELECTED = Path("runs/fma-full-v1/selected/fusion.json")


def encoder_spec(data, digest, seed, dropout):
    sources = {kind: seed_run(kind, seed) for kind in ("cnn", "ft")}
    return {
        "dataset": DATASET, "dataset_sha256": digest, "seed": seed,
        "genre_dropout": dropout, "encoder_runs": sources,
        "encoder_sha256": {kind: file_hash(Path("runs") / run / "model.pt") for kind, run in sources.items()},
        "preprocessing_sha256": {name: file_hash(data.path / name) for name in
                                 ("preprocess.json", "stats.npz", "feature_schema.json", "genre_vocab.json")},
        "feature_completion_sha256": file_hash(data.path / "features-complete.json"),
    }


def prepare_embeddings(data, seeds, device, params, digest):
    root = STUDY / "embeddings"
    specs = {seed: encoder_spec(data, digest, seed, params["genre_dropout"]) for seed in seeds}
    pending = []
    for seed in seeds:
        directory = root / f"s{seed}"
        if not directory.exists():
            pending.append(seed)
        elif json.loads((directory / "source.json").read_text()) != specs[seed]:
            raise ValueError(f"Cached encoders or input changed: {directory}")
    if pending:
        features = embeddings(data, pending, device, params, digest)
        for seed in pending:
            with new_directory(root / f"s{seed}") as out:
                np.save(out / "features.npy", features[seed].cpu().numpy(), allow_pickle=False)
                write_json(out / "source.json", specs[seed])
    return specs


def fit(model, stats, embedding, counts, positive_indices, params, seed):
    train_idx, valid_idx = positive_indices
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    best, best_epoch, best_state, history = math.inf, 0, None, []
    valid_embedding = embedding[valid_idx] if embedding is not None else None
    for epoch in range(1, params["epochs"] + 1):
        model.train()
        order = train_idx[torch.randperm(len(train_idx), generator=generator).to(train_idx.device)]
        for batch in order.split(params["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            output = model(stats[batch], embedding[batch] if embedding is not None else None)
            # Positive targets were selected before batching; zero has no percentage error.
            loss = positive_target_mape(output.expm1(), counts[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            prediction = model.predict_count(stats[valid_idx], valid_embedding)
            score = float(positive_target_mape(prediction, counts[valid_idx]))
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation MAPE")
        history.append({"epoch": epoch, "validation_mape_fraction": score})
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= params["patience"]:
            break
    model.load_state_dict(best_state)
    return history, best_epoch


def train_heads(data, seeds, variants, device, encoder_specs, architecture, digest):
    neighbors = STUDY / "neighbors"
    protocol = build_neighbors(data.path, neighbors)
    frame = pd.read_parquet(neighbors / "features.parquet", columns=["track_id", *STAT_COLUMNS])
    if not np.array_equal(data.manifest.track_id, frame.track_id):
        raise ValueError("Neighbor statistics and manifest are not aligned")
    raw_stats = frame[list(STAT_COLUMNS)].to_numpy(dtype=np.float64)
    counts_np = data.manifest.listens.to_numpy(dtype=np.float32)
    if not np.isfinite(raw_stats).all() or (raw_stats < 0).any():
        raise ValueError("Neighbor statistics must be finite and nonnegative")
    if not np.isfinite(counts_np).all() or (counts_np < 0).any():
        raise ValueError("Play counts must be finite and nonnegative")
    indices = {name: data.indices(name) for name in ("training", "validation", "test")}
    eligible = {name: rows[counts_np[rows] > 0] for name, rows in indices.items()}
    if not len(eligible["training"]) or not len(eligible["validation"]):
        raise ValueError("Training and validation need tracks with nonzero play counts")
    zero_counts = {name: len(rows) - len(eligible[name]) for name, rows in indices.items()}
    positive_indices = [torch.as_tensor(eligible[name], device=device) for name in ("training", "validation")]
    counts = torch.as_tensor(counts_np, device=device)
    stats = torch.as_tensor(raw_stats, dtype=torch.float32, device=device)
    normalization = neighbor_normalization(raw_stats[indices["training"]])
    original_params = architecture["training"]
    config_arch = {k: v for k, v in architecture.items() if k != "training"}
    params = {
        "learning_rate": original_params["learning_rate"], "weight_decay": original_params["weight_decay"],
        "gradient_clip": 1.0, "epochs": 50, "patience": 8, "batch_size": 128,
    }
    for seed in seeds:
        embedding = None
        for variant in variants:
            uses_embedding = variant != "stats"
            if uses_embedding and embedding is None:
                cached = np.load(STUDY / f"embeddings/s{seed}/features.npy", allow_pickle=False)
                if cached.shape != (len(counts_np), 192):
                    raise ValueError("Wrong cached CNN/FT embedding shape")
                embedding = torch.as_tensor(cached, device=device)
            inputs = embedding if uses_embedding else None
            model_spec = dict(
                embedding_dim=192 if uses_embedding else 0, hidden_dim=architecture["head_dim"],
                dropout=architecture["dropout"], normalization=normalization,
            )
            if variant == "direct":
                model_spec = {"architecture": config_arch, "n_genres": data.n_genres}
            config = {
                "schema_version": 1, "variant": variant, "dataset": DATASET, "dataset_sha256": digest,
                "seed": seed, "stat_columns": list(STAT_COLUMNS) if variant != "direct" else [],
                "model": model_spec, "training": params, "loss": "fractional_mape_positive_counts",
                "selection": "validation_mape_fraction", "zero_target_counts": zero_counts,
                "device": device,
            }
            if variant != "direct":
                config.update(reference_protocol_hash=protocol["protocol_hash"], neighbor_features_sha256=protocol["feature_hash"])
            if uses_embedding:
                config.update(encoder_specs[seed])
            directory = STUDY / f"s{seed}-{variant}"
            if directory.exists():
                if json.loads((directory / "config.json").read_text(encoding="utf-8")) != config:
                    raise ValueError(f"Previous model differs from the requested protocol: {directory}")
                continue
            print(f"Fitting seed {seed}, {variant}", flush=True)
            torch.manual_seed(seed)
            model = build_count_head(config).to(device)
            history, best_epoch = fit(model, stats, inputs, counts, positive_indices, params, seed)
            with new_directory(directory) as out, torch.inference_mode():
                write_json(out / "config.json", config)
                write_json(out / "selection.json", history[best_epoch - 1])
                pd.DataFrame(history).to_csv(out / "history.csv", index=False)
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "head.pt")
                for split in ("validation", "test"):
                    rows = indices[split]
                    features = inputs[rows] if inputs is not None else None
                    predicted = model.predict_count(stats[rows], features).cpu().numpy()
                    if not np.isfinite(predicted).all():
                        raise ValueError("Nonfinite predicted play count")
                    results = data.manifest.iloc[rows][["track_id", "artist_id", "listens"]].copy()
                    results["predicted_count"] = predicted
                    results.to_csv(out / f"predictions-{split}.csv", index=False)
            print(f"Saved {directory} (best epoch {best_epoch})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encode-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 3407])
    parser.add_argument("--variants", nargs="+", choices=["audio", "stats", "direct"], default=["audio", "stats", "direct"])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    data = ProcessedDataset(Path("data/processed") / DATASET)
    digest = file_hash(data.path / "manifest.parquet")
    config = json.loads(SELECTED.read_text())["config"]
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    encoder_specs = {}
    if args.encode_only or set(args.variants) != {"stats"}:
        encoder_specs = prepare_embeddings(data, args.seeds, args.device, config["training"], digest)
    if not args.encode_only:
        train_heads(data, args.seeds, args.variants, args.device, encoder_specs, config, digest)


if __name__ == "__main__":
    main()
