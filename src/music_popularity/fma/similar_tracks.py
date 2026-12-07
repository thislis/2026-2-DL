"""Train-catalogue retrieval and robust play-count features for FMA."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from music_popularity.fma.common import file_hash, load_json, object_hash


NEIGHBOR_COUNT = 50
TRIM_DENOMINATOR = 10
COLUMNS = ["track_id", "trimmed_mean", "p90", "n_neighbors", "fallback", "neighbor_ids"]


def catalogue_identity(manifest, clip, artist_id):
    """Recognize a reference by either original bytes or canonical clip audio."""
    matched = manifest.loc[manifest.source_hash.eq(clip.source_hash) | manifest.audio_hash.eq(clip.clip_hash)]
    artists = matched.artist_id.dropna().unique()
    if len(artists) > 1:
        raise ValueError("The audio matches multiple catalogue artists")
    if len(artists):
        known = int(artists[0])
        if artist_id is not None and artist_id != known:
            raise ValueError("Supplied artist ID disagrees with the catalogue")
        artist_id = known
    track_id = int(matched.iloc[0].track_id) if len(matched) == 1 else None
    return track_id, artist_id


def retrieval_settings():
    return {
        "version": 1, "reference_split": "training", "known_reference_artist_only": True,
        "exclude_query_track_and_artist": True, "features": "train-standardized T148",
        "distance": "squared Euclidean; ascending track_id breaks ties",
        "genre": "same if eligible, else all; unknown queries use all",
        "k": NEIGHBOR_COUNT, "trim_fraction_per_tail": 1 / TRIM_DENOMINATOR,
        "trim_rounding": "floor", "p90": "linear, before trimming",
    }


def neighbor_protocol(data_dir):
    data_dir = Path(data_dir)
    names = ("manifest.parquet", "acoustic.parquet", "feature_schema.json", "stats.npz", "genre_vocab.json")
    protocol = {"input_hashes": {name: file_hash(data_dir / name) for name in names}, "settings": retrieval_settings()}
    protocol["protocol_hash"] = object_hash(protocol)
    return protocol


def verify_neighbor_protocol(data_dir, neighbor_dir):
    """Check the published neighbors against the extraction inputs and retrieval rules."""
    neighbor_dir = Path(neighbor_dir)
    expected = neighbor_protocol(data_dir)
    saved = load_json(neighbor_dir / "protocol.json")
    if (any(saved.get(key) != value for key, value in expected.items())
            or saved.get("feature_hash") != file_hash(neighbor_dir / "features.parquet")):
        raise ValueError(f"Neighbor artifacts differ from the requested inputs or protocol: {neighbor_dir}")
    return saved


def _ids(values, size):
    """Represent absent FMA identifiers with -1; valid catalogue IDs are positive."""
    if values is None:
        return np.full(size, -1, dtype=np.int64)
    ids = pd.array(np.atleast_1d(values), dtype="Int64").to_numpy(dtype=np.int64, na_value=-1)
    if ids.shape != (size,):
        raise ValueError("Identifier count must match feature rows")
    return ids


class SimilarTrackIndex:
    """Index of training references. Query vectors use the same train-standardized T148."""

    def __init__(self, manifest, features, genre_ids):
        rows = np.flatnonzero((manifest.split.eq("training") & manifest.artist_id.gt(0)).fillna(False))
        rows = rows[np.argsort(manifest.track_id.to_numpy()[rows], kind="stable")]
        refs = manifest.iloc[rows]
        if refs.empty:
            raise ValueError("No eligible training reference with a known artist")
        if refs.track_id.duplicated().any() or refs.track_id.isna().any():
            raise ValueError("Training reference track IDs must be present and unique")
        self.tracks = refs.track_id.to_numpy(dtype=np.int64)
        self.artists = refs.artist_id.to_numpy(dtype=np.int64)
        self.genres = np.asarray(genre_ids, dtype=np.int64)[rows]
        self.features = np.ascontiguousarray(np.asarray(features)[rows], dtype=np.float64)
        self.counts = refs.listens.to_numpy(dtype=np.float64)
        if not np.isfinite(self.features).all():
            raise ValueError("Reference features must be finite")
        if not np.isfinite(self.counts).all() or np.any(self.counts < 0):
            raise ValueError("Training reference play counts must be finite and nonnegative")

    @classmethod
    def from_dataset(cls, data):
        return cls(data.manifest, data.numeric, data.genres)

    def query(self, features, genre_ids, artist_ids=None, track_ids=None):
        """Return one row per query, in input order. Use genre 0 for unknown."""
        vectors = np.atleast_2d(np.asarray(features, dtype=np.float64))
        if vectors.shape[1:] != self.features.shape[1:] or not np.isfinite(vectors).all():
            raise ValueError("Query features must be finite and match the reference dimension")
        n = len(vectors)
        genres, artists, tracks = (_ids(values, n) for values in (genre_ids, artist_ids, track_ids))
        positions = np.minimum(np.searchsorted(self.tracks, tracks), len(self.tracks) - 1)
        in_catalogue = self.tracks[positions] == tracks
        registered_artists = self.artists[positions]
        if np.any(in_catalogue & (artists > 0) & (artists != registered_artists)):
            raise ValueError("Query artist ID conflicts with the training catalogue for this track")
        artists = np.where(in_catalogue, registered_artists, artists)
        result = [None] * n
        global_queries = []

        def search(queries, candidates, fallback):
            if not len(queries):
                return
            ref_features = self.features[candidates]
            ref_tracks = self.tracks[candidates]
            ref_artists = self.artists[candidates]
            for start in range(0, len(queries), 128):
                batch = queries[start:start + 128]
                distances = cdist(vectors[batch], ref_features, metric="sqeuclidean")
                forbidden = (tracks[batch, None] == ref_tracks) | (artists[batch, None] == ref_artists)
                distances[forbidden] = np.inf
                for query, distance in zip(batch, distances):
                    # candidates follow ascending track ID, so a stable sort resolves ties.
                    nearest = np.argsort(distance, kind="stable")[:NEIGHBOR_COUNT]
                    chosen = candidates[nearest[np.isfinite(distance[nearest])]]
                    if not len(chosen):
                        if fallback:
                            raise ValueError(f"No eligible training reference for track {tracks[query]}")
                        global_queries.append(query)
                        continue
                    values = np.sort(self.counts[chosen])
                    trim = len(values) // TRIM_DENOMINATOR
                    middle = values[trim:len(values) - trim]
                    result[query] = (int(tracks[query]) if tracks[query] >= 0 else None,
                                     float(middle.mean()), float(np.quantile(values, 0.9)),
                                     len(chosen), fallback, self.tracks[chosen].tolist())

        for genre in np.unique(genres):
            queries = np.flatnonzero(genres == genre)
            candidates = np.flatnonzero(self.genres == genre)
            if genre <= 0 or not len(candidates):
                global_queries.extend(queries)
            else:
                search(queries, candidates, False)
        search(np.asarray(global_queries, dtype=np.int64), np.arange(len(self.tracks)), True)
        return pd.DataFrame.from_records(result, columns=COLUMNS)
