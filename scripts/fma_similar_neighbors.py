"""Materialize train-only nearest-neighbor play-count statistics for the FMA manifest."""

import argparse
from pathlib import Path

from music_popularity.artifacts import new_directory
from music_popularity.fma.common import file_hash, write_json
from music_popularity.fma.similar_tracks import SimilarTrackIndex, neighbor_protocol, verify_neighbor_protocol
from music_popularity.fma.training import ProcessedDataset


def build(data_dir, output):
    if output.exists():
        return verify_neighbor_protocol(data_dir, output)

    identity = neighbor_protocol(data_dir)
    data = ProcessedDataset(data_dir)
    index = SimilarTrackIndex.from_dataset(data)
    frame = index.query(data.numeric, data.genres, data.manifest.artist_id, data.manifest.track_id)
    with new_directory(output) as staging:
        feature_path = staging / "features.parquet"
        frame.to_parquet(feature_path, index=False)
        protocol = {
            **identity,
            "feature_hash": file_hash(feature_path), "n_queries": len(frame),
            "n_training_references": len(index.tracks), "n_fallback": int(frame.fallback.sum()),
            "min_neighbors": int(frame.n_neighbors.min()), "max_neighbors": int(frame.n_neighbors.max()),
        }
        write_json(staging / "protocol.json", protocol)
    return protocol


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/fma-medium-v1"))
    parser.add_argument("--output", type=Path, default=Path("runs/fma-similar-tracks/neighbors"))
    args = parser.parse_args()
    result = build(args.data, args.output)
    print(f"{args.output}: {result['n_queries']} queries, {result['n_training_references']} training references, "
          f"{result['n_fallback']} global fallbacks")
