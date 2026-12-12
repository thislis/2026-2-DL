"""Verified raw FMA features and condition-specific training normalization."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from music_popularity.artifacts import new_directory
from .common import file_hash, load_json, object_hash, write_json
from .preprocessing import normalize_numeric
from .stanine_data import packed_mels


def fit_normalization(raw_numeric, mels, masks, train_rows):
    """Fit per-feature statistics on unique training rows and valid Mel frames."""
    rows = np.asarray(train_rows, dtype=np.int64)
    if not len(rows) or len(np.unique(rows)) != len(rows):
        raise ValueError("Normalization requires nonempty unique training rows")
    numeric = raw_numeric[rows]
    finite = np.isfinite(numeric)
    if not finite.any(axis=0).all():
        raise ValueError("A T148 feature has no finite values in retained training tracks")
    median = np.nanmedian(np.where(finite, numeric, np.nan), axis=0)
    imputed = np.where(finite, numeric, median)
    mel_sum, mel_sq = np.zeros(mels.shape[1]), np.zeros(mels.shape[1])
    frame_count = 0
    for row in rows:
        raw, mask = mels[row], masks[row]
        valid = raw[:, mask].astype(np.float64)
        if not valid.shape[1] or not np.isfinite(valid).all():
            raise ValueError(f"Invalid Mel frames at manifest row {row}")
        frame_count += valid.shape[1]
        mel_sum += valid.sum(axis=1)
        mel_sq += np.square(valid).sum(axis=1)
    mel_mean = mel_sum / frame_count
    mel_std = np.sqrt(np.maximum(mel_sq / frame_count - mel_mean**2, 0))
    return {
        "numeric_median": median, "numeric_mean": imputed.mean(axis=0),
        "numeric_std": np.maximum(imputed.std(axis=0), 1e-6),
        "mel_mean": mel_mean.astype(np.float32),
        "mel_std": np.maximum(mel_std, 1e-6).astype(np.float32),
    }


class ExperimentInputs:
    """Share one manifest-ordered Mel bank and cache each retained cohort's statistics."""

    def __init__(self, dataset_dir, manifest, output_dir, device, source_hashes, *, packed_dir=None):
        self.path = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.device = torch.device(device)
        self.source_hashes = dict(source_hashes)
        self.packed_dir = Path(packed_dir) if packed_dir is not None else self.output_dir / "mel-cache"
        self.mels = self.masks = self._device_mels = None

        for key, name in {"manifest": "manifest.parquet", "features": "features-complete.json",
                          "labels": "reference-label-spec.json"}.items():
            if file_hash(self.path / name) != self.source_hashes[key]:
                raise ValueError(f"Experiment input changed after cohort preparation: {name}")
        self.manifest = pd.read_parquet(self.path / "manifest.parquet").reset_index(drop=True)
        if not np.array_equal(self.manifest.track_id, manifest.track_id):
            raise ValueError("Cohort track IDs must match the feature source manifest order")
        if (self.manifest.track_id.duplicated().any()
                or not self.manifest.stanine_grade.isin(range(1, 10)).all()):
            raise ValueError("Source manifest requires unique tracks and integer grades 1–9")
        tracks = self.manifest.track_id.to_numpy(dtype=np.int64)
        self._row_index = pd.Index(tracks)
        self.grades = self.manifest.stanine_grade.to_numpy(dtype=np.int64)
        files = load_json(self.path / "features-complete.json")["files"]
        for name in ("acoustic.parquet", "feature_schema.json", "genre_vocab.json"):
            if name not in files or file_hash(self.path / name) != files[name]:
                raise ValueError(f"Completed feature resource is missing or changed: {name}")
        self.cache_hashes = {name: checksum for name, checksum in files.items()
                             if name.startswith("mel-cache/")}
        names = load_json(self.path / "feature_schema.json")["names"]
        acoustic = pd.read_parquet(self.path / "acoustic.parquet")
        if "track_id" in acoustic:
            acoustic = acoustic.set_index("track_id")
        if len(names) != 148 or len(set(names)) != 148 or set(acoustic.columns) != set(names):
            raise ValueError("Acoustic columns must match the ordered T148 schema")
        if acoustic.index.has_duplicates or set(acoustic.index) != set(tracks):
            raise ValueError("Acoustic track IDs differ from the source manifest")
        self.raw_numeric = acoustic.loc[tracks, names].to_numpy(dtype=np.float64)
        vocab = load_json(self.path / "genre_vocab.json")
        if vocab.get("UNK") != 0 or sorted(vocab.values()) != list(range(len(vocab))):
            raise ValueError("Genre vocabulary must map labels to consecutive IDs with UNK=0")
        self.n_genres = len(vocab)
        self.genres = np.asarray([vocab.get(str(genre), 0) for genre in self.manifest.genre], dtype=np.int64)

    def rows(self, track_ids, split):
        ids = np.asarray(track_ids)
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids):
            raise ValueError(f"{split} requires a nonempty list of integer track IDs")
        rows = self._row_index.get_indexer(ids)
        if (rows < 0).any() or len(np.unique(rows)) != len(rows):
            raise ValueError(f"{split} contains missing or duplicate track IDs")
        if not self.manifest.split.iloc[rows].eq(split).all():
            raise ValueError(f"An experiment track ID is outside its {split} split")
        return rows

    def _open_bank(self):
        if self.mels is not None:
            return
        if not self.packed_dir.exists():
            missing = [track for track in self._row_index if f"mel-cache/{track}.npz" not in self.cache_hashes]
            if missing:
                raise ValueError(f"Source Mel is missing a completion hash for track {missing[0]}")
        # Legacy packs record the hash of the exact source manifest whose track
        # order was used to write rows. Newer packs may also record explicit IDs.
        mels, masks = packed_mels(self, self.packed_dir)
        index_path = self.packed_dir / "track_ids.npy"
        if index_path.exists() and not np.array_equal(np.load(index_path, allow_pickle=False), self._row_index):
            raise ValueError("Packed Mel track IDs differ from the verified source manifest order")
        if (mels.ndim != 3 or mels.shape[:2] != (len(self.manifest), 128) or mels.shape[2] < 8
                or mels.dtype != np.float16 or masks.shape != (mels.shape[0], mels.shape[2])
                or masks.dtype != np.bool_ or not masks.any(axis=1).all()):
            raise ValueError("Packed Mel and masks do not match the source manifest dimensions")
        self.mels, self.masks = mels, masks

    def normalization(self, train_ids):
        rows = np.sort(self.rows(train_ids, "training"))
        signature = {"schema_version": 1, "source_hashes": self.source_hashes,
                     "training_tracks_sha256": object_hash(self._row_index[rows].tolist())}
        directory = self.output_dir / "normalization" / object_hash(signature)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(directory) + ".lock"):
            if not directory.exists():
                self._open_bank()
                stats = fit_normalization(self.raw_numeric, self.mels, self.masks, rows)
                with new_directory(directory) as staged:
                    np.savez_compressed(staged / "stats.npz", **stats)
                    write_json(staged / "identity.json", {**signature, "stats_sha256": file_hash(staged / "stats.npz")})
            path = directory / "stats.npz"
            digest = file_hash(path)
            if load_json(directory / "identity.json") != {**signature, "stats_sha256": digest}:
                raise ValueError(f"Normalization identity or statistics changed: {directory}")
            with np.load(path, allow_pickle=False) as stored:
                return {key: stored[key] for key in stored.files}, digest

    def batches(self, stats, *, known_genre_ids=None):
        self._open_bank()
        if (self.device.type == "cuda" and self._device_mels is None
                and torch.cuda.mem_get_info(self.device)[0] > self.mels.nbytes + 7 * 1024**3):
            bank = torch.empty(self.mels.shape, dtype=torch.float16, device=self.device)
            for start in range(0, len(bank), 128):
                bank[start:start+128].copy_(torch.from_numpy(self.mels[start:start+128].copy()))
            self._device_mels = bank
        numeric = torch.as_tensor(normalize_numeric(self.raw_numeric, stats), device=self.device)
        masks = torch.tensor(self.masks, device=self.device)
        genre_ids = self.genres
        if known_genre_ids is not None:
            genre_ids = np.where(np.isin(genre_ids, known_genre_ids), genre_ids, 0)
        genres = torch.as_tensor(genre_ids, device=self.device)
        mean = torch.tensor(stats["mel_mean"], device=self.device).view(1, 128, 1)
        std = torch.tensor(stats["mel_std"], device=self.device).view(1, 128, 1)

        def batch(rows, training_genres=None):
            row = torch.as_tensor(rows, device=self.device)
            if self._device_mels is None:
                raw = torch.as_tensor(self.mels[rows], device=self.device)
            else:
                raw = self._device_mels[row]
            mel = (raw.float() - mean) / std
            # Multiplication by a zero mask inside the encoder does not clear NaNs.
            mel = mel.masked_fill(~masks[row, None, :], 0)
            mel = mel.unsqueeze(1).contiguous(memory_format=torch.channels_last)
            return mel, numeric[row], (genres if training_genres is None else training_genres)[row], masks[row]

        return batch
