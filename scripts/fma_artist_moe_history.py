"""Create a training-only artist pilot and as-of features for normalized-v2.5."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from music_popularity.fma.artist_moe_history import (
    MATCH_COLUMNS, PROVIDERS, attach_listens, catalog_history, load_catalog, match_report,
    pilot_sample, reviewed_matches,
)
from music_popularity.fma.common import file_hash, load_json, write_json


def run(args, out):
    if load_json(args.data / "dataset.json")["version"] != "normalized-v2.5":
        raise ValueError("Expected normalized-v2.5")
    splits = ["training", "validation"] + (["test"] if args.include_test else [])
    manifest_path = args.data / "manifest.parquet"
    manifest = pd.read_parquet(manifest_path, columns=["track_id", "artist_id", "source", "split"],
                               filters=[("split", "in", splits)])
    catalog = load_catalog(args.metadata)
    targets, pairs = catalog_history(manifest, catalog)
    artists = pilot_sample(targets, size=args.size, seed=args.seed)
    names = catalog.set_index("track_id")[["artist_id", "artist_name", "track_title", "album_title"]]
    train_names = names.loc[targets.loc[targets.split.eq("training"), "track_id"]]
    artists = artists.join(train_names.groupby("artist_id").artist_name.first(), on="artist_id")
    artists.to_csv(out / "pilot-artists.csv", index=False)
    pilot = targets.loc[targets.artist_id.isin(artists.artist_id)]
    pilot.join(names.drop(columns="artist_id"), on="track_id")[
        ["track_id", "artist_id", "artist_name", "track_title", "album_title",
         "source", "cutoff_day", "has_history", "prior_track_count"]
    ].to_csv(out / "pilot-targets.csv", index=False)
    prior = pairs.loc[pairs.artist_id.isin(artists.artist_id)]
    names.loc[prior.prior_track_id.unique()].to_csv(out / "pilot-priors.csv", index_label="track_id")
    prior.to_csv(out / "pilot-pairs.csv", index=False)

    reviews = None
    input_paths = [manifest_path, args.metadata / "raw_tracks.csv", args.metadata / "raw_albums.csv"]
    if args.matches:
        records = pd.read_csv(args.matches, usecols=MATCH_COLUMNS,
                              dtype={"artist_key": "string", "recording_key": "string"})
        reviews = reviewed_matches(records, catalog)
        reviews.to_csv(out / "reviewed-matches.csv", index=False)
        input_paths.append(args.matches)
    covered = False
    if args.events:
        events = pd.read_csv(args.events, dtype={"recording_key": "string", "listener_key": "string"})
        coverage = pd.read_csv(args.coverage, dtype={"recording_key": "string"})
        targets = attach_listens(targets, pairs, reviews, events, coverage)
        covered = coverage.recording_key.isin(reviews.loc[
            reviews.track_id.isin(prior.prior_track_id) & reviews.status.eq("matched"), "recording_key"
        ]).any()
        input_paths.extend([args.events, args.coverage])
    report = match_report(artists, targets, pairs, args.provider, reviews, covered)
    report.to_csv(out / "match-report.csv", index=False)
    targets.to_parquet(out / "artist-features.parquet", index=False)
    summary = targets.groupby("split").agg(
        tracks=("track_id", "size"), artists=("artist_id", "nunique"),
        known_cutoffs=("cutoff_day", "count"), has_history=("has_history", "sum"),
        has_listens=("has_listens", "sum"),
    )
    write_json(out / "protocol.json", {
        "dataset": "normalized-v2.5", "splits": splits, "seed": args.seed,
        "inputs_sha256": {str(p): file_hash(p) for p in input_paths},
        "pilot": {"artists": len(artists), "tracks": len(pilot), "unique_prior_tracks": prior.prior_track_id.nunique(),
                  "artists_with_history": artists.has_history.sum(), "tracks_with_history": pilot.has_history.sum()},
        "summary": summary.to_dict(orient="index"),
        "provider": args.provider, "matches": reviews.status.value_counts().to_dict() if args.matches else None,
        "external_observations_supplied": bool(args.events),
        "as_of": "UTC day before target registration and album release, both event timestamps strictly earlier",
        "deduplication": "earliest available normalized artist/title within each target's prior catalog",
        "career_length_unit": "days after first earlier registration and release were both known",
        "window": "complete [start_at, end_at) from release through cutoff, one source per run",
    })
    print(summary.to_string())
    print(f"Pilot: {len(artists)} artists, {len(pilot)} targets, {prior.prior_track_id.nunique()} prior tracks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/normalized-v2.5"))
    parser.add_argument("--metadata", type=Path, default=Path("data/raw/fma/fma_metadata"))
    parser.add_argument("--output", type=Path, default=Path("runs/fma-artist-moe/pilot-history-s42"))
    parser.add_argument("--size", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-test", action="store_true", help="Include test features after model selection")
    parser.add_argument("--provider", choices=PROVIDERS)
    parser.add_argument("--matches", type=Path, help="Reviewed CSV with " + ",".join(MATCH_COLUMNS))
    parser.add_argument("--events", type=Path, help="CSV recording_key,listened_at,available_at[,listener_key]")
    parser.add_argument("--coverage", type=Path, help="CSV recording_key,start_at,end_at. Complete UTC windows.")
    args = parser.parse_args()
    if bool(args.provider) != bool(args.matches):
        parser.error("Supply --provider and --matches together.")
    if bool(args.events) != bool(args.coverage) or (args.events and not args.matches):
        parser.error("Listening data require --events, --coverage, --provider and --matches.")
    if args.output.exists():
        parser.error("Choose a fresh --output directory.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / "pilot"
        staging.mkdir()
        run(args, staging)
        staging.rename(args.output)
    print(args.output / "artist-features.parquet")


if __name__ == "__main__":
    main()
