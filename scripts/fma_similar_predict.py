"""Predict one track with the trained MAPE residual head and its training catalogue."""

import argparse
import json
import math
from pathlib import Path

import torch

from fma_loss_comparison import DATASET, encoder, seed_run
from fma_similar_training import STUDY
from music_popularity.fma.common import file_hash
from music_popularity.fma.preprocessing import prepare_clip
from music_popularity.fma.similar_model import STAT_COLUMNS, load_residual
from music_popularity.fma.similar_tracks import SimilarTrackIndex, catalogue_identity, verify_neighbor_protocol
from music_popularity.fma.training import ProcessedDataset


def predict(audio, genre, artist_id, segment_start, seed, device):
    data_dir = Path("data/processed") / DATASET
    data = ProcessedDataset(data_dir)
    protocol = verify_neighbor_protocol(data_dir, STUDY / "neighbors")
    head, config = load_residual(STUDY / f"s{seed}-audio", device)
    digest = protocol["input_hashes"]["manifest.parquet"]
    if (config["reference_protocol_hash"] != protocol["protocol_hash"] or config["dataset_sha256"] != digest
            or config["neighbor_features_sha256"] != protocol["feature_hash"]):
        raise ValueError("Trained residual head and reference catalogue do not match")
    if artist_id is not None and artist_id <= 0:
        raise ValueError("FMA artist IDs must be positive")
    if genre != "unknown" and genre not in data.vocab:
        raise ValueError(f"Unknown genre label {genre!r}. Choose from {', '.join(data.vocab)} or use unknown.")
    clip = prepare_clip(audio, segment_start=segment_start, genre=genre, preprocess=data.preprocess,
                        stats=data.stats, genre_vocab=data.vocab)
    track_id, artist_id = catalogue_identity(data.manifest, clip, artist_id)
    reference = SimilarTrackIndex.from_dataset(data).query(clip.x_num, clip.genre_id, artist_id, track_id).iloc[0]
    stats = torch.tensor([[reference[name] for name in STAT_COLUMNS]], dtype=torch.float32, device=device)
    encoders = {}
    for kind in ("cnn", "ft"):
        run = config["encoder_runs"][kind]
        if run != seed_run(kind, seed) or file_hash(Path("runs") / run / "model.pt") != config["encoder_sha256"][kind]:
            raise ValueError(f"Trained {kind} encoder and residual head do not match")
        encoders[kind] = encoder(data, kind, seed, device, digest)
    with torch.inference_mode():
        mel = torch.as_tensor(clip.mel[None], device=device)
        mask = torch.as_tensor(clip.valid_frame_mask[None], device=device)
        numeric = torch.as_tensor(clip.x_num[None], device=device)
        genre_id = torch.tensor([clip.genre_id], device=device)
        embedding = torch.cat([encoders["cnn"](mel, mask), encoders["ft"](numeric, genre_id)], dim=1)
        prediction = head.predict_count(stats, embedding).item()
    if not math.isfinite(prediction):
        raise ValueError("The model returned a non-finite play count")
    return {"predicted_count": prediction, "trimmed_mean": float(reference.trimmed_mean),
            "p90": float(reference.p90), "n_neighbors": int(reference.n_neighbors),
            "global_genre_fallback": bool(reference.fallback), "neighbor_ids": reference.neighbor_ids,
            "catalogue_track_id": track_id, "excluded_artist_id": artist_id, "genre": genre,
            "segment_start_sec": clip.segment_start_sec, "seed": seed}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--genre", default="unknown")
    parser.add_argument("--artist-id", type=int, help="FMA artist to exclude from the references")
    parser.add_argument("--segment-start", type=float, help="Crop start in seconds (default: centered)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    print(json.dumps(predict(**vars(args)), indent=2, allow_nan=False))
