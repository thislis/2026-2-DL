"""Read normalized FMA tabular features alongside the original packed Mel frames."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .common import load_json
from .preprocessing import normalize_mel


def _random_span(size, limit):
    width = torch.randint(1, min(size, limit) + 1, ()).item()
    start = torch.randint(size - width + 1, ()).item()
    return slice(start, start + width)


class NormalizedFMA(Dataset):
    """Fusion inputs for one fixed split, with optional training-only Mel masking."""

    def __init__(self, path, split, *, augment=False,
                 packed_dir=Path("runs/fma-stanine-resplit-v2/mel-cache")):
        if split not in ("training", "validation", "test"):
            raise ValueError(f"Unknown FMA split: {split}")
        if augment and split != "training":
            raise ValueError("Mel masking is only available for training")
        self.augment = augment
        path = Path(path)
        self.packed_dir = Path(packed_dir).resolve()
        self._bank = None
        info = load_json(path / "dataset.json")
        if load_json(self.packed_dir / "source.json") != info["mel_source"]:
            raise ValueError("Packed Mel cache does not match the source manifest and features")
        names = info["model_inputs"]["numeric"]
        vocab = load_json(path / "genre_vocab.json")
        if len(names) != 148 or len(set(names)) != 148 or vocab.get("UNK") != 0:
            raise ValueError("Expected the T148 schema and a genre vocabulary with UNK=0")
        self.n_genres = len(vocab)
        with np.load(path / "mel-stats.npz", allow_pickle=False) as stats:
            self.stats = {key: stats[key] for key in ("mel_mean", "mel_std")}
        if (any(a.shape != (128,) or not np.isfinite(a).all() for a in self.stats.values())
                or np.any(self.stats["mel_std"] <= 0)):
            raise ValueError("Invalid training statistics for the 128 Mel bands")

        frame = pd.read_parquet(
            path / "manifest.parquet", filters=[("split", "=", split)],
            columns=["track_id", "mel_row", "genre", "log_listens", "stanine_grade", "train_weight", *names],
        )
        self.rows = frame.mel_row.to_numpy(dtype=np.int64)
        self.train_weights = None
        if split == "training":
            self.train_weights = torch.tensor(frame.train_weight.to_numpy(), dtype=torch.double)
        self.features = {
            "x_num": torch.from_numpy(frame[names].to_numpy(dtype=np.float32, copy=True)),
            "genre_id": torch.tensor(frame.genre.map(vocab).fillna(0).to_numpy(), dtype=torch.long),
            "log_listens": torch.tensor(frame.log_listens.to_numpy(), dtype=torch.float32),
            "stanine_grade": torch.tensor(frame.stanine_grade.to_numpy(), dtype=torch.long),
            "track_id": torch.tensor(frame.track_id.to_numpy(), dtype=torch.long),
        }

    def __len__(self):
        return len(self.rows)

    def __getstate__(self):
        # Windows workers reopen the memory maps instead of serializing the full cache.
        return {**self.__dict__, "_bank": None}

    def __getitem__(self, index):
        if self._bank is None:
            mels = np.load(self.packed_dir / "mels.npy", mmap_mode="r", allow_pickle=False)
            masks = np.load(self.packed_dir / "masks.npy", mmap_mode="r", allow_pickle=False)
            if (mels.shape[1:] != (128, 1292) or masks.shape != (len(mels), 1292)
                    or masks.dtype != np.bool_ or np.any((self.rows < 0) | (self.rows >= len(mels)))):
                raise ValueError("Invalid packed Mel dimensions, masks or row mapping")
            self._bank = mels, masks
        mels, masks = self._bank
        row = self.rows[index]
        mask = masks[row].copy()
        if not mask.any():
            raise ValueError(f"No valid Mel frames at source row {row}")
        mel = normalize_mel(mels[row], self.stats)
        mel[:, :, ~mask] = 0
        if self.augment:
            valid = np.flatnonzero(mask)
            mel[:, :, valid[_random_span(len(valid), 32)]] = 0
            mel[:, _random_span(128, 4), :] = 0
        sample = {key: values[index] for key, values in self.features.items()}
        sample["mel"] = torch.from_numpy(mel)
        sample["valid_frame_mask"] = torch.from_numpy(mask)
        return sample
