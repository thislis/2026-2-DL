"""Fine-tune both FMA encoders for ordinal grades, then export held-out predictions."""
import argparse
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from fma_loss_comparison import encoder, seed_run
from fma_similar_neighbors import build as build_neighbors
from music_popularity.artifacts import load_config, new_directory
from music_popularity.fma.common import file_hash, load_json, object_hash, write_json
from music_popularity.fma.similar_model import STAT_COLUMNS, neighbor_normalization
from music_popularity.fma.similar_tracks import SimilarTrackIndex
from music_popularity.fma.stanine import (StanineModel, decode_logits, fit_label_spec, label_grades,
                                          load_stanine, ordinal_loss)
from music_popularity.fma.stanine_data import packed_mels
from music_popularity.fma.training import ProcessedDataset, _write_epoch_checkpoint


STUDY = Path("runs/fma-stanine-rankit")
DATA = Path("data/processed/fma-medium-v1")
ORIGINAL_FUSION = Path("runs/fma-full-v1/selected/fusion.json")
NEIGHBORS = Path("runs/fma-similar-tracks/neighbors")


class BatchInputs:
    def __init__(self, data, study, device):
        self.device = device
        self.mels, self.masks = packed_mels(data, study / "mel-cache")
        if device == "cuda" and torch.cuda.mem_get_info()[0] > self.mels.nbytes + 7 * 1024**3:
            print("Loading quantized Mel bank into GPU memory", flush=True)
            # Copy in bounded blocks so host memory use is modest.
            bank = torch.empty(self.mels.shape, dtype=torch.float16, device=device)
            for start in range(0, len(bank), 128):
                bank[start:start+128].copy_(torch.from_numpy(self.mels[start:start+128].copy()))
            self.mels = bank
        self.mask = torch.tensor(self.masks, device=device)
        self.numeric = torch.as_tensor(data.numeric, device=device)
        self.mean, self.std = [torch.tensor(data.stats[k], dtype=torch.float32, device=device).view(1, 128, 1)
                               for k in ("mel_mean", "mel_std")]

    def get(self, indices, genres, neighbors):
        row = torch.as_tensor(indices, device=self.device)
        raw = (self.mels[row] if isinstance(self.mels, torch.Tensor)
               else torch.as_tensor(self.mels[indices], device=self.device))
        mel = ((raw.float() - self.mean) / self.std).unsqueeze(1)
        return (mel.contiguous(memory_format=torch.channels_last), self.numeric[row],
                genres[row], self.mask[row], neighbors[row] if neighbors is not None else None)


def neighbor_data(data):
    protocol = build_neighbors(data.path, NEIGHBORS)
    stats = pd.read_parquet(NEIGHBORS / "features.parquet").set_index("track_id")
    return (stats.loc[data.manifest.track_id, list(STAT_COLUMNS)].to_numpy(dtype=np.float32),
            SimilarTrackIndex.from_dataset(data), protocol)


def masked_inputs(data, seed, rate, references):
    train = data.indices("training")
    removed = train[np.random.default_rng(seed).random(len(train)) < rate]
    genres = data.genres.copy()
    genres[removed] = 0
    if references is None:
        return genres, None
    stats, index, _ = references
    # Validation/test retain their known genres. Dropped training genres retrieve globally.
    stats = stats.copy()
    if len(removed):
        rows = data.manifest.iloc[removed]
        global_refs = index.query(data.numeric[removed], genres[removed], rows.artist_id, rows.track_id)
        stats[removed] = global_refs[list(STAT_COLUMNS)].to_numpy()
    return genres, stats


def config_for(data, spec, seed, variant, architecture, params, references, device):
    sources = {kind: seed_run(kind, seed) for kind in ("cnn", "ft")}
    config = {
        "schema_version": 1, "task": "stanine", "seed": seed, "variant": variant, "dataset": data.path.name,
        "dataset_sha256": spec["dataset_sha256"], "label_spec_sha256": object_hash(spec), "cutoffs": spec["cutoffs"],
        "n_genres": data.n_genres, "architecture": architecture, "training": params,
        "encoder_runs": sources, "encoder_sha256": {k: file_hash(Path("runs") / v / "model.pt") for k, v in sources.items()},
        "preprocessing_sha256": {n: file_hash(data.path / n) for n in
                                 ("preprocess.json", "stats.npz", "feature_schema.json", "genre_vocab.json")},
        "feature_completion_sha256": file_hash(data.path / "features-complete.json"),
        "train_precision": "bfloat16-mixed" if device == "cuda" and torch.cuda.is_bf16_supported() else "float32",
        "selection": "validation_grade_mae", "loss": "ordinal_bce",
    }
    if variant == "neighbors":
        protocol = references[2]
        config.update(reference_protocol_hash=protocol["protocol_hash"], neighbor_features_sha256=protocol["feature_hash"])
    return config


def predict_rows(model, inputs, indices, genres, neighbors, batch_size):
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start:start+batch_size]
            scores = model.score(*inputs.get(batch, genres, neighbors))
            logits = model.logits_from_score(scores)
            grade, _ = decode_logits(logits)
            outputs.append(torch.cat([scores[:, None], grade[:, None], logits.sigmoid()], dim=1).cpu().numpy())
    predictions = np.concatenate(outputs)
    if not np.isfinite(predictions).all():
        raise ValueError("Nonfinite stanine predictions")
    return predictions


def prediction_table(data, indices, grades, predicted):
    table = data.manifest.iloc[indices][["track_id", "artist_id", "listens"]].copy()
    table["grade"] = grades[indices]
    table["predicted_grade"] = predicted[:, 1].astype(int)
    table["score"] = predicted[:, 0]
    for k in range(1, 9):
        table[f"q{k}"] = predicted[:, k+1]
    return table


def fit(data, inputs, grades, config, genres, neighbors, study, device):
    seed, variant, params = config["seed"], config["variant"], config["training"]
    destination = study / f"s{seed}-{variant}"
    if destination.exists():
        if load_json(destination / "config.json") != config:
            raise ValueError(f"Completed run differs from the requested protocol: {destination}")
        return
    print(f"{destination.name}: loading pretrained CNN and FT", flush=True)
    torch.manual_seed(seed)
    base = StanineModel(data.n_genres, variant, **config["architecture"])
    for kind, attr in (("cnn", "audio_encoder"), ("ft", "tabular_encoder")):
        enc = encoder(data, kind, seed, "cpu", config["dataset_sha256"])
        getattr(base, attr).load_state_dict(enc.state_dict())
    train, valid = (data.indices(split) for split in ("training", "validation"))
    if neighbors is not None:
        norm = neighbor_normalization(neighbors[train])
        base.neighbor_mean.copy_(torch.tensor(norm["log_mean"]))
        base.neighbor_scale.copy_(torch.tensor(norm["log_scale"]))
    model = base.to(device, memory_format=torch.channels_last)
    labels = torch.as_tensor(grades, device=device)
    genres = torch.as_tensor(genres, device=device)
    if neighbors is not None:
        neighbors = torch.as_tensor(neighbors, device=device)
    encoders = [*model.audio_encoder.parameters(), *model.tabular_encoder.parameters()]
    encoder_ids = {id(p) for p in encoders}
    optimizer = torch.optim.AdamW([
        {"params": encoders, "lr": params["encoder_learning_rate"]},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": params["learning_rate"]},
    ], weight_decay=params["weight_decay"])
    generator = torch.Generator().manual_seed(seed)
    checkpoint = study / "checkpoints" / f"{destination.name}.pt"
    signature = {"config": object_hash(config), "device": device, "torch": str(torch.__version__)}
    history, best_epoch, best_error, best_state = [], 0, float("inf"), None
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["signature"] != signature:
            raise ValueError(f"Checkpoint signature differs: {checkpoint}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, best_epoch, best_error, best_state = (saved[k] for k in ("history", "best_epoch", "best_error", "best_state"))
        generator.set_state(saved["shuffle_rng"])
        torch.set_rng_state(saved["cpu_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"])
        del saved
        print(f"Resumed {destination.name} after epoch {len(history)}", flush=True)
    batch_size = params["batch_size"]
    mixed = config["train_precision"] == "bfloat16-mixed"
    for epoch in range(len(history) + 1, params["epochs"] + 1):
        if epoch - 1 - best_epoch >= params["patience"]:
            break
        started = time.perf_counter()
        model.train()
        total = torch.zeros((), device=device)
        order = train[torch.randperm(len(train), generator=generator).numpy()]
        for start in range(0, len(order), batch_size):
            rows = order[start:start+batch_size]
            args = inputs.get(rows, genres, neighbors)
            if mixed:
                # Keep audio masks/activations in the same dtype through the convolutional blocks.
                args = (args[0].bfloat16(), *args[1:])
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=mixed):
                loss = ordinal_loss(model(*args), labels[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), params["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(rows)
        predicted = predict_rows(model, inputs, valid, genres, neighbors, batch_size)
        error = float(np.abs(predicted[:, 1] - grades[valid]).mean())
        history.append({"epoch": epoch, "training_bce": float(total.item() / len(train)),
                        "validation_grade_mae": error, "seconds": time.perf_counter()-started})
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _write_epoch_checkpoint(checkpoint, {
            "signature": signature, "config": config, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "best_epoch": best_epoch, "best_error": best_error, "best_state": best_state, "history": history,
            "shuffle_rng": generator.get_state(), "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
        })
        print(f"{destination.name} epoch {epoch}: val grade MAE {error:.4f}, best {best_epoch}, "
              f"{history[-1]['seconds']:.1f}s", flush=True)
    model.load_state_dict(best_state)
    with new_directory(destination) as staged:
        write_json(staged / "config.json", config)
        torch.save(best_state, staged / "model.pt")
        pd.DataFrame(history).to_csv(staged / "history.csv", index=False)
        write_json(staged / "selection.json", {"epoch": best_epoch, "validation_grade_mae": best_error})
        prediction_table(data, valid, grades, predict_rows(model, inputs, valid, genres, neighbors, batch_size)
                         ).to_csv(staged / "predictions-validation.csv", index=False)
    print(f"Completed {destination.name}", flush=True)


def export_test(data, inputs, grades, config, neighbor_stats, study, selection, device):
    run = f"s{config['seed']}-{config['variant']}"
    directory = study / run
    if (selection["dataset_sha256"] != config["dataset_sha256"]
            or selection["model_sha256"][run] != file_hash(directory / "model.pt")):
        raise ValueError(f"Model or dataset changed after validation selection: {run}")
    model, saved_config = load_stanine(directory, device)
    if any(saved_config[k] != v for k, v in config.items() if k != "train_precision"):
        raise ValueError(f"Test inputs differ from training: {run}")
    idx = data.indices("test")
    genres = torch.as_tensor(data.genres, device=device)
    neighbors = torch.as_tensor(neighbor_stats, device=device) if neighbor_stats is not None else None
    pred = predict_rows(model, inputs, idx, genres, neighbors, config["training"]["batch_size"])
    with NamedTemporaryFile(dir=directory, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        prediction_table(data, idx, grades, pred).to_csv(tmp, index=False)
        os.replace(tmp, directory / "predictions-test.csv")
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2026, 3407])
    parser.add_argument("--variants", nargs="+", choices=["audio", "neighbors"], default=["audio", "neighbors"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--config", type=Path, default=Path("configs/stanine-rankit/training.toml"))
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--test-only", action="store_true")
    args = parser.parse_args()
    params = load_config(args.config)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("Specify distinct seeds and variants")
    if min(params["epochs"], params["patience"], params["batch_size"]) < 1:
        parser.error("Epochs, patience and batch size must be positive")
    data = ProcessedDataset(DATA)
    digest = file_hash(data.path / "manifest.parquet")
    training = data.manifest.iloc[data.indices("training")]
    spec = fit_label_spec(training.listens, training.track_id, digest)
    specfile = args.study / "label-spec.json"
    args.study.mkdir(parents=True, exist_ok=True)
    with FileLock(str(specfile) + ".lock"):
        if specfile.exists() and load_json(specfile) != spec:
            raise ValueError("Study uses a different reference label mapping")
        if not specfile.exists():
            temporary = specfile.with_suffix(".tmp")
            write_json(temporary, spec)
            os.replace(temporary, specfile)
    grades = label_grades(data.manifest.listens, spec["cutoffs"])
    selection = load_json(args.study / "selection.json") if args.test_only else None
    architecture = {k: v for k, v in load_json(ORIGINAL_FUSION)["config"].items() if k not in {"training", "kind"}}
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    inputs = BatchInputs(data, args.study, args.device)
    references = None
    for seed in args.seeds:
        for variant in args.variants:
            if variant == "neighbors" and references is None:
                references = neighbor_data(data)
            ref = references if variant == "neighbors" else None
            config = config_for(data, spec, seed, variant, architecture, params, ref, args.device)
            if args.test_only:
                export_test(data, inputs, grades, config, ref[0] if ref else None, args.study, selection, args.device)
            else:
                lock = args.study / f"s{seed}-{variant}.lock"
                with FileLock(str(lock), timeout=0):
                    genres, stats = masked_inputs(data, seed, params["genre_dropout"], ref)
                    fit(data, inputs, grades, config, genres, stats, args.study, args.device)


if __name__ == "__main__":
    main()
