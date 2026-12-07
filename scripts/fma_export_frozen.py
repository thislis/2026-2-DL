"""Export a loss-study head with the exact audio and tabular encoders it was trained on."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from music_popularity.fma.inference.bundle import export_bundle, file_hash, read_json, write_json
from music_popularity.fma.models import build_model
from music_popularity.fma.training import load_run


def export_candidate(study, seed, loss, destination):
    result = study / f"s{seed}-{loss}"
    spec = read_json(result / "configuration.json")
    if spec["seed"] != seed or spec["loss"] != loss:
        raise ValueError("Head and requested experiment differ")
    # The CNN run already contains the T148 background, Mel fixture and preprocessing
    # metadata used by both frozen encoders.
    source = Path("runs") / f"fma-full-v1-cnn-s{seed}"
    provenance = read_json(source / "metadata.json")
    if provenance["dataset_sha256"] != spec["dataset_sha256"]:
        raise ValueError("Reference run and head use different datasets")
    config = dict(spec["architecture"], n_genres=len(read_json(source / "genre_vocab.json")))
    config.setdefault("n_features", 148)
    model = build_model(config, config["n_genres"])
    for kind, attribute in (("cnn", "audio_encoder"), ("ft", "tabular_encoder")):
        run_id = f"fma-full-v1-{kind}-s{seed}"
        if file_hash(Path("runs") / run_id / "model.pt") != spec["encoders"][kind]:
            raise ValueError(f"Frozen encoder checksum mismatch for {run_id}")
        encoder_model, _, encoder_meta = load_run(run_id, "cpu")
        if encoder_meta["resource_hashes"] != provenance["resource_hashes"]:
            raise ValueError(f"Preprocessing mismatch for {run_id}")
        setattr(model, attribute, getattr(encoder_model, attribute))
    model.head.load_state_dict(torch.load(result / "head.pt", weights_only=True, map_location="cpu"))
    model.eval()
    name = f"fma-performance-frozen-{loss}-s{seed}"
    validation = next(row for row in read_json(result / "metrics.json") if row["split"] == "validation")
    common_fields = ("schema_version", "dataset", "dataset_sha256", "data_provenance", "resource_hashes",
                     "target", "n_training", "n_validation")
    metadata = {key: provenance[key] for key in common_fields}
    metadata.update(run_id=name, kind="fusion", seed=seed, training=spec["training"], loss=loss,
                    device=spec["device"], best_epoch=validation["best_epoch"], selection_split="validation",
                    selection_metric=spec["selection"], frozen_encoders=spec["encoders"],
                    head_sha256=file_hash(result / "head.pt"))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as directory:
        stage = Path(directory) / name
        (stage / "xai").mkdir(parents=True)
        for resource, digest in provenance["resource_hashes"].items():
            if file_hash(source / resource) != digest:
                raise ValueError(f"Resource checksum mismatch for {resource}")
            shutil.copyfile(source / resource, stage / resource)
        for resource in ("xai/background.npz", "smoke_input.npz"):
            shutil.copyfile(source / resource, stage / resource)
        with np.load(stage / "smoke_input.npz", allow_pickle=False) as clip, torch.inference_mode():
            args = [torch.as_tensor(clip[key]).unsqueeze(0) for key in ("mel", "x_num", "genre_id", "valid_frame_mask")]
            expected = model(*args).item()
        write_json(stage / "metadata.json", metadata)
        write_json(stage / "model_config.json", config)
        write_json(stage / "smoke_expected.json", {"predicted_log_listens": expected})
        torch.save(model.state_dict(), stage / "model.pt")
        return export_bundle(stage, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("runs/fma-performance-v2-loss"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=["log_mse", "count_mae"], default="count_mae")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.study / f"s{args.seed}-{args.loss}" / "bundle"
    print(export_candidate(args.study, args.seed, args.loss, output))
