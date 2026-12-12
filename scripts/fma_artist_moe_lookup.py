"""Find recording candidates in public artist catalogs. No events, credentials or FMA counts are exported."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time
import unicodedata
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from music_popularity.fma.common import write_json


USER_AGENT = "FMA-Artist-MoE/0.1 (https://github.com/thislis/2026-2-DL)"


def normalized(s):
    return "".join(c for c in unicodedata.normalize("NFKC", s).casefold() if c.isalnum())


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def lookup(row, provider):
    if provider == "musicbrainz":
        params = dict(query=f"artist:{quote(row.artist_name)} AND recording:{quote(row.track_title)}",
                      limit=10, fmt="json")
        url = "https://musicbrainz.org/ws/2/recording/?" + urlencode(params)
    else:
        params = dict(method="track.getInfo", artist=row.artist_name, track=row.track_title,
                      api_key=os.environ["LASTFM_API_KEY"], format="json")
        url = "https://ws.audioscrobbler.com/2.0/?" + urlencode(params)
    req = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urlopen(req, timeout=12) as r:
        response = json.load(r)
    if provider == "musicbrainz":
        return [dict(recording_key=item["id"], title=item["title"],
                     artists=[(a["artist"]["id"], a["artist"]["name"]) for a in item["artist-credit"]],
                     albums=[a["title"] for a in item.get("releases", [])])
                for item in response["recordings"]]
    if response.get("error") == 6:
        return []
    if "error" in response:
        raise ValueError(f"Last.fm API {response['error']}")
    track = response["track"]
    artist = track["artist"]
    return [dict(recording_key=track.get("mbid") or track.get("url", ""), title=track["name"],
                 artists=[(artist.get("mbid") or artist.get("url", ""), artist["name"])],
                 albums=[track.get("album", {}).get("title", "")])]


def classify(row, candidates):
    """Three fields must agree before a candidate is flagged for review."""
    exact = []
    for item in candidates:
        if len(item["artists"]) != 1:
            continue
        artist_key, name = item["artists"][0]
        if (artist_key and item["recording_key"] and normalized(row.album_title)
                and normalized(name) == normalized(row.artist_name)
                and normalized(item["title"]) == normalized(row.track_title)
                and normalized(row.album_title) in {normalized(s) for s in item["albums"]}):
            exact.append((artist_key, item["recording_key"]))
    if len(set(exact)) == 1:
        return "candidate", *exact[0]
    return ("ambiguous" if candidates else "unmatched", "", "")


def run(pilot, output, provider, all_tracks=False, limit=None, previous=None):
    targets = pd.read_csv(pilot / "pilot-targets.csv", keep_default_na=False)
    targets = targets.sort_values(["artist_id", "has_history", "track_id"], ascending=[True, False, True])
    if all_tracks:
        prior = pd.read_csv(pilot / "pilot-priors.csv", keep_default_na=False)
        targets = pd.concat([targets, prior]).drop_duplicates("track_id")
    else:
        targets = targets.drop_duplicates("artist_id")
    if limit is not None:
        targets = targets.head(limit)
    if provider == "lastfm" and not os.environ.get("LASTFM_API_KEY"):
        raise ValueError("LASTFM_API_KEY is required to request Last.fm metadata")
    completed = {}
    if previous:
        previous_info = json.loads((previous / "lookup.json").read_text(encoding="utf-8"))
        if previous_info["provider"] != provider:
            raise ValueError("Incompatible provider")
        for line in (previous / "candidates.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            completed[record["track_id"]] = record["candidates"]
    output.mkdir(parents=True, exist_ok=False)
    start, attempts, failures, rows = time.monotonic(), 0, 0, []
    with (output / "candidates.jsonl").open("x", encoding="utf-8") as log:
        for row in targets.itertuples():
            decision = ("not_queried", "", "")
            reason = ""
            if row.track_id in completed:
                candidates = completed[row.track_id]
                decision = classify(row, candidates)
                log.write(json.dumps({"track_id": row.track_id, "candidates": candidates},
                                     ensure_ascii=False) + "\n")
            elif failures < 3:
                if attempts:
                    time.sleep(1.6)
                attempts += 1
                try:
                    candidates = lookup(row, provider)
                    decision = classify(row, candidates)
                    failures = 0
                    log.write(json.dumps({"track_id": row.track_id, "candidates": candidates},
                                         ensure_ascii=False) + "\n")
                    log.flush()
                except (HTTPError, URLError, TimeoutError, OSError, ValueError, KeyError) as error:
                    # Do not serialize exception strings, which may contain the API key.
                    reason = "HTTP " + str(error.code) if isinstance(error, HTTPError) else type(error).__name__
                    decision = ("network_error", "", "")
                    failures += 1
                    if isinstance(error, HTTPError) and error.code in (401, 403, 429):
                        failures = 3
                    if failures < 3:
                        time.sleep(5 ** failures)
            status, artist_key, recording_key = decision
            rows.append(dict(track_id=row.track_id, artist_id=row.artist_id, artist_key=artist_key,
                             recording_key=recording_key, status=status, evidence=reason))
    pd.DataFrame(rows).to_csv(output / "candidates.csv", index=False)
    summary = dict(provider=provider, attempts=attempts, cached=len(completed),
                   elapsed_seconds=round(time.monotonic() - start, 2),
                   statuses=dict(Counter(r["status"] for r in rows)),
                   errors=dict(Counter(r["evidence"] for r in rows if r["evidence"])),
                   review_required=True, all_tracks=all_tracks)
    write_json(output / "lookup.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--provider", choices=["musicbrainz", "lastfm"], required=True)
    p.add_argument("--all-tracks", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--previous", type=Path, help="Reuse successful public queries from this lookup directory")
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    run(args.pilot, args.output, args.provider, args.all_tracks, args.limit, args.previous)
