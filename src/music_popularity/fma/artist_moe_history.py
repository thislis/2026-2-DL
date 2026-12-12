"""As-of FMA catalog history and optional reviewed, time-stamped listen records."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .artist_history import history_features


CATALOG_FEATURES = ["prior_track_count", "prior_album_count", "career_length"]
LISTEN_FEATURES = ["prior_listens_mean", "prior_listens_median", "prior_listens_max",
                   "recent_90d_listens", "unique_listeners_90d", "popularity_growth"]
MATCH_COLUMNS = ["track_id", "artist_id", "artist_key", "recording_key", "status", "evidence"]
PROVIDERS = ("listenbrainz", "lastfm")


def load_catalog(root):
    tracks = pd.read_csv(root / "raw_tracks.csv", usecols=[
        "track_id", "artist_id", "artist_name", "track_title", "album_id",
        "album_title", "track_date_created",
    ])
    albums = pd.read_csv(root / "raw_albums.csv", usecols=["album_id", "album_date_released"])
    return tracks.merge(albums, how="left", on="album_id", validate="many_to_one")


def catalog_history(manifest, catalog):
    """Return one row per target and a separate target/earlier-work relation."""
    if manifest.track_id.duplicated().any() or manifest.track_id.isna().any():
        raise ValueError("Target IDs must be unique and non-null")
    if manifest.groupby("artist_id").split.nunique().gt(1).any():
        raise ValueError("An artist crosses dataset splits")
    catalog = catalog.copy()
    for col in ("track_date_created", "album_date_released"):
        catalog[col] = pd.to_datetime(catalog[col], utc=True, format="mixed").dt.normalize()
    cat = catalog.set_index("track_id", verify_integrity=True)
    artists = manifest.track_id.map(cat.artist_id)
    if artists.isna().any() or artists.ne(manifest.artist_id).any():
        raise ValueError("Manifest and catalog artist IDs disagree")
    dates = history_features(manifest.track_id, catalog)
    targets = manifest[["track_id", "artist_id", "split", "source"]].reset_index(drop=True).copy()
    targets["cutoff_day"] = dates.cutoff_day
    targets["catalog_prior_tracks"] = dates.prior_tracks
    # Quarantine same-title variants even when no external recording ID is available.
    title = cat.track_title.str.normalize("NFKC").str.casefold().str.replace(r"[\W_]", "", regex=True)
    targets["title_key"] = targets.track_id.map(title)
    earlier = pd.DataFrame({
        "prior_track_id": cat.index, "artist_id": cat.artist_id,
        "prior_album_id": cat.album_id, "prior_title": title,
        "released": cat.album_date_released,
        "available": cat[["track_date_created", "album_date_released"]].max(axis=1, skipna=False),
    }).reset_index(drop=True)
    pairs = targets.loc[dates.prior_tracks.gt(0), ["track_id", "artist_id", "title_key", "cutoff_day"]]
    pairs = pairs.merge(earlier.dropna(subset=["available"]), on="artist_id")
    valid = (pairs.available.lt(pairs.cutoff_day) & pairs.prior_track_id.ne(pairs.track_id)
             & pairs.prior_title.fillna("").ne("") & pairs.prior_title.ne(pairs.title_key))
    pairs = (pairs.loc[valid].sort_values(["available", "prior_track_id"])
             .drop_duplicates(["track_id", "prior_title"]).reset_index(drop=True))
    grouped = pairs.groupby("track_id")
    known = dates.prior_tracks.notna()
    targets["prior_track_count"] = targets.track_id.map(grouped.size()).fillna(0).where(known)
    targets["prior_album_count"] = targets.track_id.map(grouped.prior_album_id.nunique()).fillna(0).where(known)
    targets["career_length"] = (targets.cutoff_day - targets.track_id.map(grouped.available.min())).dt.days
    targets["has_history"] = targets.prior_track_count.gt(0).astype("int8")
    targets[LISTEN_FEATURES] = np.nan
    targets["has_listens"] = np.int8(0)
    targets["observed_recordings"] = 0
    return targets.drop(columns="title_key"), pairs.drop(columns=["title_key", "prior_title"])


def pilot_sample(targets, size=100, seed=42):
    """Proportional stratification by training source membership and known history."""
    train = targets.loc[targets.split.eq("training")]
    artists = train.groupby("artist_id").agg(
        source_group=("source", lambda s: "+".join(sorted(set(s)))),
        n_tracks=("track_id", "size"), has_history=("has_history", "max"),
    )
    if not 0 < size <= len(artists):
        raise ValueError("Pilot size must be between one and the number of training artists")
    groups = artists.groupby(["source_group", "has_history"], sort=True)
    quota = groups.size() * size / len(artists)
    seats = np.floor(quota).astype(int)
    extra = (quota - seats).sort_values(ascending=False, kind="stable").index[:size - seats.sum()]
    seats.loc[extra] += 1
    rng = np.random.default_rng(seed)
    sample = pd.concat([g.sample(n=int(seats.loc[k]), random_state=rng) for k, g in groups])
    return sample.reset_index().sort_values("artist_id", ignore_index=True)


def reviewed_matches(records, catalog):
    """Accept a single reviewed decision per FMA track. Block conflicting IDs."""
    reviews = records[MATCH_COLUMNS].copy()
    if reviews.track_id.duplicated().any():
        raise ValueError("Supply one reviewed decision per FMA track")
    raw_artist = reviews.track_id.map(catalog.set_index("track_id").artist_id)
    if raw_artist.isna().any() or raw_artist.ne(reviews.artist_id).any():
        raise ValueError("Match and catalog artist IDs disagree")
    for name in ["artist_key", "recording_key", "status", "evidence"]:
        reviews[name] = reviews[name].astype("string").str.strip().replace("", pd.NA)
    if not reviews.status.isin(["matched", "ambiguous", "unmatched", "network_error"]).all():
        raise ValueError("Unrecognized match status")
    if reviews.evidence.isna().any():
        raise ValueError("Document the evidence for every match decision")
    selected = reviews.loc[reviews.status.eq("matched")]
    if selected.artist_key.isna().any():
        raise ValueError("A matched artist requires an external artist key")
    conflicts = (selected.groupby("artist_id").artist_key.transform("nunique").gt(1)
                 | selected.groupby("artist_key").artist_id.transform("nunique").gt(1)
                 | selected.groupby("recording_key").artist_id.transform("nunique").gt(1))
    reviews.loc[selected.index[conflicts], "status"] = "ambiguous"
    return reviews


def _parse_times(frame, cols):
    frame = frame.copy()
    for col in cols:
        frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
    if frame.recording_key.isna().any() or frame.recording_key.eq("").any():
        raise ValueError("Missing recording key")
    return frame


def attach_listens(targets, pairs, reviews, events, coverage):
    """Aggregate a single source. Windows are certified, complete [start, end) UTC.

    Event timestamps are ISO 8601. An absent event counts as zero only for a
    recording whose complete observation period covers release through cutoff.
    """
    windows = _parse_times(coverage, ["start_at", "end_at"]).set_index("recording_key", verify_integrity=True)
    if not windows.start_at.lt(windows.end_at).all():
        raise ValueError("Invalid observation window")
    events = _parse_times(events, ["listened_at", "available_at"])
    if events.listened_at.isna().any() or events.available_at.lt(events.listened_at).any():
        raise ValueError("Invalid listen or availability timestamp")
    if "listener_key" not in events:
        events["listener_key"] = pd.NA
    # Only identifiable duplicates can be discarded without conflating distinct listeners.
    duplicate = events.duplicated(["recording_key", "listened_at", "listener_key"], keep="first")
    if (duplicate & events.listener_key.notna()).any():
        raise ValueError("Duplicate listener events require upstream deduplication")
    recordings = reviews.loc[reviews.status.eq("matched")].set_index("track_id").recording_key
    work = pairs.assign(recording_key=pairs.prior_track_id.map(recordings),
                        target_key=pairs.track_id.map(recordings)).dropna(subset=["recording_key", "target_key"])
    work = work.loc[work.recording_key.ne(work.target_key)].drop_duplicates(["track_id", "recording_key"])
    work = work.join(windows, on="recording_key", how="inner")
    work = work.loc[work.start_at.le(work.released) & work.end_at.ge(work.cutoff_day)]
    by_recording = {key: group for key, group in events.groupby("recording_key")}
    empty = events.iloc[:0]
    rows = []
    for track, group in work.groupby("track_id"):
        day = group.cutoff_day.iloc[0]
        recent = day - pd.Timedelta(days=90)
        previous = day - pd.Timedelta(days=180)
        counts, users = [], set()
        complete_users = True
        n_recent = n_previous = 0
        for item in group.itertuples():
            logs = by_recording.get(item.recording_key, empty)
            logs = logs.loc[logs.listened_at.ge(item.released) & logs.listened_at.lt(day)]
            if logs.available_at.isna().any():
                continue
            logs = logs.loc[logs.available_at.lt(day)]
            counts.append(len(logs))
            current = logs.loc[logs.listened_at.ge(recent)]
            n_recent += len(current)
            n_previous += logs.listened_at.between(previous, recent, inclusive="left").sum()
            complete_users &= current.listener_key.notna().all()
            users.update(current.listener_key.dropna())
        if not counts:
            continue
        window_start = group.start_at.max()
        rows.append(dict(track_id=track, observed_recordings=len(counts), has_listens=1,
                         prior_listens_mean=np.mean(counts), prior_listens_median=np.median(counts),
                         prior_listens_max=max(counts),
                         recent_90d_listens=n_recent if window_start <= recent else np.nan,
                         unique_listeners_90d=len(users) if window_start <= recent and complete_users else np.nan,
                         popularity_growth=np.log1p(n_recent) - np.log1p(n_previous)
                         if window_start <= previous else np.nan))
    result = targets.copy()
    if rows:
        values = pd.DataFrame(rows).set_index("track_id")
        for column in values:
            result[column] = result.track_id.map(values[column])
        result["has_listens"] = result.has_listens.fillna(0).astype("int8")
        result["observed_recordings"] = result.observed_recordings.fillna(0).astype("int64")
    return result


def match_report(artists, targets, pairs, provider=None, reviews=None, has_events=False):
    """Report pilot denominators even if a provider is unavailable."""
    pilot = targets.loc[targets.artist_id.isin(artists.artist_id)]
    prior = pairs.loc[pairs.artist_id.isin(artists.artist_id), "prior_track_id"].unique()
    warm = pilot.loc[pilot.has_history.eq(1)]
    rows = []
    for name in PROVIDERS:
        decisions = (reviews.loc[reviews.artist_id.isin(artists.artist_id)]
                     if name == provider and reviews is not None else None)
        checked = decisions is not None and decisions.status.ne("network_error").any()
        measured = checked and has_events
        matched = decisions.loc[decisions.status.eq("matched")] if checked else None
        checked_priors = checked and (decisions.track_id.isin(prior) & decisions.status.ne("network_error")).any()
        metrics = [
            ("identified_artists", matched.artist_id.nunique() if checked else None, len(artists)),
            ("matched_prior_tracks", matched.loc[matched.recording_key.notna(), "track_id"].isin(prior).sum()
             if checked_priors else None, len(prior)),
            ("artists_with_listens", pilot.loc[pilot.has_listens.eq(1), "artist_id"].nunique()
             if measured else None, len(artists)),
            ("tracks_with_listens", pilot.has_listens.sum() if measured else None, len(pilot)),
            ("tracks_with_listens_given_history", warm.has_listens.sum() if measured else None, len(warm)),
            ("recent_90d_coverage", pilot.recent_90d_listens.notna().sum() if measured else None, len(pilot)),
        ]
        if decisions is not None:
            answered = decisions.loc[decisions.status.ne("network_error")]
            metrics.extend([
                ("artists_reviewed", answered.artist_id.nunique(), len(artists)),
                ("artists_network_error", decisions.loc[decisions.status.eq("network_error"),
                                                        "artist_id"].nunique(), len(artists)),
                ("prior_tracks_reviewed", answered.track_id.isin(prior).sum(), len(prior)),
            ])
        for metric, count, total in metrics:
            available = count is not None and total > 0
            rows.append(dict(provider=name, metric=metric, numerator=count if available else None,
                             denominator=total, rate=count / total if available else None,
                             status="measured" if available else "unavailable"))
    return pd.DataFrame(rows)
