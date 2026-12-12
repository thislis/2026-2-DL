"""Explain one validation track and compare a normalized edit with fixed context."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from music_popularity.fma.artist_moe_data import BANDS, is_medium, load_frame, read_history
from music_popularity.fma.artist_moe_training import FusionRows
from music_popularity.fma.common import file_hash, load_json, object_hash
from music_popularity.fma.models.artist_moe import ArtistMoE, compare_edits, explain_inputs


def load_edit(path):
    """Read already standardized Mel [1,128,T], T148 [148] and mask [T]."""
    with np.load(path, allow_pickle=False) as arrays:
        mel = np.asarray(arrays["mel"], dtype=np.float32).squeeze()
        x = np.asarray(arrays["x_num"], dtype=np.float32).squeeze()
        valid = arrays["valid_frame_mask"].squeeze()
    if (mel.ndim != 2 or mel.shape[0] != 128 or mel.shape[1] < 8 or x.shape != (148,)
            or valid.shape != (mel.shape[1],) or not np.isin(valid, [0, 1]).all()
            or not valid.any() or not np.isfinite(mel).all() or not np.isfinite(x).all()):
        raise ValueError("Expected finite normalized Mel [1,128,T], T148 [148] and valid mask [T]")
    return {"mel": torch.from_numpy(mel)[None, None], "x_num": torch.from_numpy(x)[None],
            "valid_frame_mask": torch.from_numpy(valid.astype(bool))[None]}


def explain(run, track_id=None, edited=None):
    protocol = load_json(run / "protocol.json")
    cfg = protocol["config"]
    dataset = Path(cfg["dataset"])
    if (file_hash(dataset / "dataset.json") != protocol["dataset_sha256"]
            or file_hash(dataset / "manifest.parquet") != protocol["manifest_sha256"]):
        raise ValueError("Dataset differs from the training run")
    if protocol["history_sha256"] and file_hash(cfg["history"]) != protocol["history_sha256"]:
        raise ValueError("Artist history differs from the training run")
    frame, names = load_frame(dataset)
    if object_hash(names) != protocol["names_sha256"]:
        raise ValueError("Unexpected T148 order")
    valid = frame.loc[frame.split == "validation"].reset_index(drop=True)
    matching = is_medium(valid) if track_id is None else valid.track_id.eq(track_id)
    if not matching.any():
        raise ValueError("track_id must belong to validation")
    index = int(valid.index[matching][0])
    checkpoint = torch.load(run / "model.pt", map_location="cpu", weights_only=True)
    if (checkpoint["step"] != protocol["best_step"] or checkpoint["model_args"] != protocol["model_args"]
            or checkpoint["history_stats"] != protocol["history_stats"]):
        raise ValueError("Checkpoint and training protocol differ")
    model = ArtistMoE(**checkpoint["model_args"]).eval()
    model.load_state_dict(checkpoint["model"])
    table = read_history(cfg.get("history"), cfg["history_mode"])
    sample = FusionRows(valid, cfg, table, checkpoint["history_stats"])[index]
    fixed = {k: sample[k][None] for k in ("genre_id", "history", "history_mask")}
    original = {k: sample[k][None] for k in ("mel", "x_num", "valid_frame_mask")}
    candidate = load_edit(edited) if edited else original
    result = compare_edits(model, original, candidate, **fixed)
    if edited is None and result["prediction_delta"].item() != 0:
        raise ValueError("Repeated inference on the original clip was inconsistent")

    def describe(batch, output):
        scores = explain_inputs(model, batch, **fixed)
        row = {"prediction": output["prediction"].item(),
               "x_num": dict(zip(names, scores["x_num"][0].tolist())),
               "mel_frames": scores["mel_frames"][0].tolist(),
               "mel_bands": scores["mel_bands"][0].tolist()}
        for key in ("gate_probs", "experts"):
            if output[key] is not None:
                row[key] = dict(zip(BANDS, output[key][0].tolist()))
        return row

    return {
        "split": "validation", "track_id": int(sample["track_id"]), "condition": protocol["condition"],
        "step": checkpoint["step"], "genre_id": int(sample["genre_id"]),
        "history_observed": dict(zip(checkpoint["history_stats"]["names"],
                                     sample["history_mask"].bool().tolist())),
        "edited": str(edited) if edited else None,
        "method": "Input times gradient of final count, standardized zero reference, CPU float32",
        "before": describe(original, result["before"]),
        "after": describe(candidate, result["after"]),
        **{k: result[k].item() if result[k] is not None else None
           for k in ("prediction_delta", "gate_effect", "expert_effect")},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Folder with protocol.json and model.pt")
    parser.add_argument("--track-id", type=int, help="Defaults to the first Medium validation track")
    parser.add_argument("--edited", type=Path, help="NPZ with normalized mel, x_num, valid_frame_mask")
    parser.add_argument("--output", type=Path, help="New JSON file, defaults to <run>/edit-comparison.json")
    args = parser.parse_args()
    path = args.output or args.run / "edit-comparison.json"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    report = explain(args.run, args.track_id, args.edited)
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    print(f"Validation track {report['track_id']} delta {report['prediction_delta']:.6f} -> {path}")


if __name__ == "__main__":
    main()
