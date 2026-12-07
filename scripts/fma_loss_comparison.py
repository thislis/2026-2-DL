"""Paired loss comparison for the FMA fusion model with versioned outputs."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from music_popularity.artifacts import new_directory, write_json
from music_popularity.fma.common import file_hash
from music_popularity.fma.evaluation import evaluate
from music_popularity.fma.models import build_model
from music_popularity.fma.performance import count_metrics
from music_popularity.fma.training import ProcessedDataset, _TorchDataset, _settings, load_run, regression_loss, train


DATASET = "fma-medium-v1"
STUDY = Path("runs/fma-performance-v2-loss")
LOSSES = ("log_mse", "count_mae")
SPLITS = ("training", "validation", "test")


def seed_run(kind, seed):
    return f"fma-full-v1-{kind}-s{seed}"


def encoder(data, kind, seed, device, manifest_digest):
    model, _, meta = load_run(seed_run(kind, seed), device)
    if meta["seed"] != seed or meta["kind"] != kind or meta["dataset_sha256"] != manifest_digest:
        raise ValueError(f"Encoder provenance differs: {kind}, seed={seed}")
    for name, digest in meta["resource_hashes"].items():
        if file_hash(data.path / name) != digest:
            raise ValueError(f"Encoder preprocessing differs: {name}")
    return (model.audio_encoder if kind == "cnn" else model.tabular_encoder).eval()


def embeddings(data, seeds, device, params, manifest_digest):
    # Decode once for all seeds. Only the train partition receives genre dropout.
    indices = np.arange(len(data.targets))
    train_idx = data.indices("training")
    loader = DataLoader(_TorchDataset(data, indices, data.genres, True), batch_size=32)
    encoders, genre_by_seed, result = {}, {}, {}
    for seed in seeds:
        encoders[seed] = [encoder(data, kind, seed, device, manifest_digest) for kind in ("cnn", "ft")]
        genre = data.genres.copy()
        dropout = np.random.default_rng(seed).random(len(train_idx)) < params["genre_dropout"]
        genre[train_idx[dropout]] = 0
        genre_by_seed[seed] = torch.as_tensor(genre, device=device)
        result[seed] = []
    offset = 0
    print(f"Encoding {len(indices):,} tracks for {len(seeds)} seeds", flush=True)
    with torch.inference_mode():
        for mel, numeric, _, mask, _ in loader:
            mel, numeric, mask = mel.to(device), numeric.to(device), mask.to(device)
            stop = offset + len(mel)
            for seed, (audio, tabular) in encoders.items():
                x = torch.cat([audio(mel, mask), tabular(numeric, genre_by_seed[seed][offset:stop])], dim=1)
                result[seed].append(x.cpu())
            offset = stop
            if offset % 4096 == 0 or offset == len(indices):
                print(f"Encoded {offset:,}/{len(indices):,} tracks", flush=True)
    return {seed: torch.cat(batches).to(device) for seed, batches in result.items()}


def fit_head(features, targets, split_ids, architecture, params, n_genres, seed, loss_name, device):
    # The two arms share head initialization, batch permutations and dropout seeds.
    torch.manual_seed(seed)
    head = build_model(architecture, n_genres).head.to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    training = split_ids["training"]
    valid = split_ids["validation"]
    count_scale = max(1.0, targets[training].double().expm1().mean().item())
    valid_counts = targets[valid].double().expm1()
    train_tensor = torch.as_tensor(training, device=device)
    best, best_epoch, best_state, history = math.inf, 0, None, []
    for epoch in range(1, params["epochs"] + 1):
        head.train()
        order = train_tensor[torch.randperm(len(training), generator=generator).to(device)]
        for batch in order.split(params["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            output = head(features[batch]).squeeze(-1)
            loss = regression_loss(output, targets[batch], loss_name, count_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), params["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
        head.eval()
        with torch.no_grad():
            predicted = head(features[valid]).squeeze(-1).double().expm1().clamp_min(0)
            score = float((predicted - valid_counts).abs().sum() / valid_counts.sum() * 100)
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation WAPE")
        history.append({"epoch": epoch, "validation_wape_pct": score})
        if score < best:
            best, best_epoch, best_state = score, epoch, copy.deepcopy(head.state_dict())
        if epoch - best_epoch >= params["patience"]:
            break
    head.load_state_dict(best_state)
    return head.eval(), history, best_epoch


def paired_wape(seeds, split):
    """Artist-cluster bootstrap of seed-mean count-MAE minus log-MSE WAPE."""
    deltas, reference = [], None
    for seed in seeds:
        errors = []
        for loss in LOSSES:
            frame = pd.read_csv(STUDY / f"s{seed}-{loss}/predictions-{split}.csv").sort_values("track_id")
            frame = frame.reset_index(drop=True)
            keys = frame[["track_id", "artist_id", "listens"]]
            if reference is None:
                reference = keys
            elif not reference.equals(keys):
                raise ValueError("Cannot pair tracks, artists and targets across runs")
            errors.append((frame.predicted_count - frame.listens).abs())
        deltas.append(errors[1] - errors[0])
    totals = reference.assign(delta=np.mean(deltas, axis=0)).groupby("artist_id", dropna=False)[["listens", "delta"]].sum()
    counts, delta = totals.to_numpy().T
    rng = np.random.default_rng(42)
    picks = rng.integers(0, len(counts), size=(1000, len(counts)))
    changes = 100 * delta[picks].sum(axis=1) / counts[picks].sum(axis=1)
    return {"split": split, "measure": "WAPE percentage points, count_mae minus log_mse",
            "difference": float(100 * delta.sum() / counts.sum()), "ci95": np.quantile(changes, [.025, .975]).tolist(),
            "resamples": len(picks), "bootstrap_seed": 42, "training_seeds": seeds, "n_artists": len(counts)}


def frozen(seeds, device, config):
    data = ProcessedDataset(Path("data/processed") / DATASET)
    split_ids = {split: data.indices(split) for split in SPLITS}
    artists = [set(data.manifest.iloc[idx].artist_id.dropna()) for idx in split_ids.values()]
    if any(artists[i] & artists[j] for i in range(3) for j in range(i)):
        raise ValueError("Artist overlap between FMA partitions")
    architecture = dict(config)
    params = dict(architecture.pop("training"))
    # Large batches amortize GPU launch overhead for the small, cached head.
    params.update(batch_size=128, gradient_clip=1.0, epochs=50, patience=8)
    manifest_digest = file_hash(data.path / "manifest.parquet")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    targets = torch.as_tensor(data.targets, device=device)
    pending = [seed for seed in seeds if any(not (STUDY / f"s{seed}-{loss}").exists() for loss in LOSSES)]
    features = embeddings(data, pending, device, params, manifest_digest) if pending else {}
    for seed in seeds:
        for loss in LOSSES:
            directory = STUDY / f"s{seed}-{loss}"
            spec = dict(dataset=DATASET, dataset_sha256=manifest_digest, architecture=architecture, training=params,
                        encoders={kind: file_hash(Path("runs") / seed_run(kind, seed) / "model.pt") for kind in ("cnn", "ft")},
                        seed=seed, loss=loss, selection="validation_wape_pct", device=device)
            if directory.exists():
                if json.loads((directory / "configuration.json").read_text()) != spec:
                    raise ValueError(f"Incompatible previous comparison: {directory}")
                continue
            print(f"Training frozen head: seed={seed}, loss={loss}", flush=True)
            head, history, best_epoch = fit_head(features[seed], targets, split_ids, architecture, params, data.n_genres, seed, loss, device)
            with new_directory(directory) as out, torch.no_grad():
                write_json(out / "configuration.json", spec)
                torch.save({k:v.cpu() for k,v in head.state_dict().items()}, out / "head.pt")
                pd.DataFrame(history).to_csv(out / "history.csv", index=False)
                scores = []
                for split in ("validation", "test"):
                    indices = split_ids[split]
                    frame = data.manifest.iloc[indices][["track_id", "artist_id", "listens"]].copy()
                    pred = head(features[seed][indices]).squeeze(-1).double().expm1().clamp_min(0).cpu().numpy()
                    frame["predicted_count"] = pred
                    frame.to_csv(out / f"predictions-{split}.csv", index=False)
                    scores.append(dict(split=split, seed=seed, loss=loss, best_epoch=best_epoch,
                                       **count_metrics(frame.track_id.to_numpy(), frame.listens.to_numpy(), pred)))
                write_json(out / "metrics.json", scores)
            print(f"Saved {directory} (best epoch {best_epoch})", flush=True)
    intervals = [paired_wape(seeds, split) for split in ("validation", "test")]
    write_json(STUDY / ("paired-wape-" + "-".join(map(str, seeds)) + ".json"), intervals)
    return [row for seed in seeds for loss in LOSSES for row in json.loads((STUDY / f"s{seed}-{loss}/metrics.json").read_text())]


def end_to_end(seeds, device, config):
    rows = []
    digest = file_hash(Path("data/processed") / DATASET / "manifest.parquet")
    for seed in seeds:
        historical = seed_run("fusion", seed)
        historical_meta = Path("runs") / historical / "metadata.json"
        reuse = historical_meta.is_file() and json.loads(historical_meta.read_text(encoding="utf-8"))["device"] == device
        reference = historical if reuse else f"fma-performance-v2-fusion-log-mse-{device}-s{seed}"
        run = f"fma-performance-v2-fusion-count-mae-{device}-s{seed}"
        for loss, run_id in zip(LOSSES, (reference, run)):
            experiment = copy.deepcopy(config)
            experiment["training"]["loss"] = loss
            ft, cnn = seed_run("ft", seed), seed_run("cnn", seed)
            root = Path("runs") / run_id
            if not root.exists():
                train(experiment, DATASET, run_id, seed=seed, device=device, init_ft_run=ft, init_cnn_run=cnn)
            meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
            architecture, fit = _settings(experiment)
            saved = json.loads((root / "model_config.json").read_text())
            saved.pop("n_genres")
            if (meta["dataset_sha256"], meta["init_ft_run"], meta["init_cnn_run"], meta["seed"],
                    meta["training"], meta["device"], saved) != (digest, ft, cnn, seed, fit, device, architecture):
                raise ValueError(f"Existing experiment differs from paired protocol: {root}")
            for split in ("validation", "test"):
                path = root / f"predictions-{split}.csv"
                if not path.exists() and run_id != historical:
                    evaluate(run_id, split=split, device=device)
                frame = pd.read_csv(path)
                rows.append(dict(split=split, loss=loss, seed=seed, best_epoch=meta["best_epoch"],
                                 **count_metrics(frame.track_id, frame.actual_count, frame.predicted_count)))
    STUDY.mkdir(parents=True, exist_ok=True)
    write_json(STUDY / ("end-to-end-" + device + "-" + "-".join(map(str, seeds)) + ".json"), rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["frozen", "end-to-end"], default="frozen")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 2026, 3407])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("seeds must be distinct")
    config = json.loads(Path("runs/fma-full-v1/selected/fusion.json").read_text())["config"]
    if args.mode == "frozen":
        rows = frozen(args.seeds, args.device, config)
    else:
        rows = end_to_end(args.seeds, args.device, config)
    print(pd.DataFrame(rows).groupby(["split", "loss"])[["wape_pct", "mae_count", "top_recall"]].mean())


if __name__ == "__main__":
    main()
