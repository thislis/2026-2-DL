"""Lossless, contiguous Mel storage for repeated whole-encoder training."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from filelock import FileLock

from music_popularity.artifacts import new_directory
from .common import file_hash, load_json, write_json


def packed_mels(data, directory):
    """Store the original quantized Mel and frame mask, in manifest order."""
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock"):
        return _read_or_pack(data, directory)


def _read_or_pack(data, directory):
    signature = {"manifest": file_hash(data.path / "manifest.parquet"),
                 "features": file_hash(data.path / "features-complete.json")}
    if not directory.exists():
        print(f"Packing {len(data.manifest):,} source Mel files", flush=True)
        with new_directory(directory) as staged:
            tracks = data.manifest.track_id.to_numpy()

            def read(track):
                name = f"mel-cache/{track}.npz"
                path = data.path / name
                if file_hash(path) != data.cache_hashes[name]:
                    raise ValueError(f"Source Mel changed: {track}")
                with np.load(path, allow_pickle=False) as item:
                    return item["mel"].astype(np.float16), item["valid_frame_mask"].astype(bool)

            first, mask = read(tracks[0])
            mel_map = np.lib.format.open_memmap(staged / "mels.npy", mode="w+", dtype=np.float16,
                                                 shape=(len(tracks), *first.shape))
            mask_map = np.lib.format.open_memmap(staged / "masks.npy", mode="w+", dtype=bool,
                                                  shape=(len(tracks), len(mask)))
            with ThreadPoolExecutor(max_workers=4) as pool:
                for start in range(0, len(tracks), 128):
                    for i, (mel, valid) in enumerate(pool.map(read, tracks[start:start+128]), start):
                        mel_map[i], mask_map[i] = mel, valid
            mel_map.flush()
            mask_map.flush()
            del mel_map, mask_map
            write_json(staged / "source.json", signature)
    if load_json(directory / "source.json") != signature:
        raise ValueError("Packed Mel cache does not match the processed dataset")
    return tuple(np.load(directory / name, mmap_mode="r", allow_pickle=False)
                 for name in ("mels.npy", "masks.npy"))
