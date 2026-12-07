"""Artist history available strictly before the target's release/registration day."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _utc_day(values):
    return pd.to_datetime(values, format="mixed", utc=True, errors="raise").dt.normalize()


def _prior_values(targets, events, column):
    """Return the most recent earlier daily value, preserving the target row order."""
    result = np.full(len(targets), np.nan)
    eligible = targets.dropna(subset=["day", "artist_id"])
    if not eligible.empty and not events.empty:
        prior = pd.merge_asof(
            eligible.sort_values("day"), events.sort_values("day"),
            on="day", by="artist_id", direction="backward", allow_exact_matches=False,
        )
        result[prior.position.to_numpy()] = prior[column]
    return result


def history_features(target_ids, catalog, snapshots=None):
    """Use dated catalog metadata and optional historical artist-level stream totals.

    catalog columns: track_id, artist_id, track_date_created, album_date_released.
    snapshots columns: artist_id, observed_at, prior_listens. Each value must be
    the total already observable at observed_at. Ties on the cutoff day are excluded.
    """
    catalog = catalog.copy()
    if catalog.track_id.isna().any() or catalog.track_id.duplicated().any():
        raise ValueError("Catalog track IDs must be unique and present")
    created = _utc_day(catalog.track_date_created)
    released = _utc_day(catalog.album_date_released)
    dates = pd.concat([created, released], axis=1)
    catalog["cutoff"] = dates.min(axis=1, skipna=False)
    catalog["available"] = dates.max(axis=1, skipna=False)
    catalog["artist_id"] = pd.to_numeric(catalog.artist_id).astype("Int64")
    catalog.loc[catalog.artist_id <= 0, "artist_id"] = pd.NA
    target = catalog.set_index("track_id").reindex(target_ids)
    target = target.rename(columns={"cutoff": "day"})[["day", "artist_id"]].reset_index(drop=True)
    target["position"] = np.arange(len(target))
    events = (catalog.groupby(["artist_id", "available"]).size()
              .groupby(level="artist_id").cumsum().rename("prior_tracks").reset_index()
              .rename(columns={"available": "day"}))
    counts = _prior_values(target, events, "prior_tracks")
    known = target.day.notna() & target.artist_id.notna()
    counts[known & np.isnan(counts)] = 0
    listens = np.full(len(target), np.nan)
    if snapshots is not None:
        if not {"artist_id", "observed_at", "prior_listens"}.issubset(snapshots):
            raise ValueError("Snapshot CSV requires artist_id, observed_at, prior_listens")
        observed = snapshots[["artist_id", "observed_at", "prior_listens"]].copy()
        observed["artist_id"] = pd.to_numeric(observed.artist_id).astype("Int64")
        observed["time"] = pd.to_datetime(observed.observed_at, format="mixed", utc=True, errors="raise")
        observed["prior_listens"] = pd.to_numeric(observed.prior_listens, errors="raise")
        if (observed.isna().any().any() or (observed.artist_id <= 0).any()
                or observed.duplicated(["artist_id", "time"]).any()
                or not np.isfinite(observed.prior_listens).all() or (observed.prior_listens < 0).any()):
            raise ValueError("Invalid artist, observation time or prior listens in snapshots")
        observed["day"] = observed.time.dt.normalize()
        daily = observed.sort_values("time").drop_duplicates(["artist_id", "day"], keep="last")
        listens = _prior_values(target, daily, "prior_listens")
    return pd.DataFrame({
        "track_id": np.asarray(target_ids), "cutoff_day": target.day,
        "prior_tracks": counts, "prior_listens": listens,
    })
