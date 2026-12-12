"""Catalog candidate queries are separate from verified, point-in-time features."""
from types import SimpleNamespace
from urllib.error import HTTPError

import pandas as pd

from scripts import fma_artist_moe_lookup as lookup


def test_album_and_unique_recording_are_required():
    row = SimpleNamespace(artist_name="Band", track_title="Title", album_title="Debut")
    hit = dict(artists=[("xyz", "Band")], title="title", albums=["Debut"], recording_key="r1")
    assert lookup.classify(row, [hit]) == ("candidate", "xyz", "r1")
    assert lookup.classify(row, [hit, dict(hit, recording_key="r2")])[0] == "ambiguous"
    assert lookup.classify(row, [dict(hit, albums=["Other record"])])[0] == "ambiguous"
    assert lookup.classify(row, [dict(hit, artists=[("x", "Band"), ("y", "Guest")])])[0] == "ambiguous"


def test_resume_reuses_only_completed_lookups(tmp_path, monkeypatch):
    tracks = pd.DataFrame(dict(track_id=[1, 2], artist_id=[5, 6], has_history=[1, 0]))
    tracks.to_csv(tmp_path / "pilot-targets.csv", index=False)
    monkeypatch.setattr(lookup.time, "sleep", lambda _: None)
    calls = []

    def fetch(row, provider):
        calls.append(row.track_id)
        if len(calls) == 2:
            raise HTTPError("https://example.org", 503, "unavailable", {}, None)
        return []

    monkeypatch.setattr(lookup, "lookup", fetch)
    lookup.run(tmp_path, tmp_path / "first", "musicbrainz")
    records = pd.read_csv(tmp_path / "first" / "candidates.csv")
    assert list(records.status) == ["unmatched", "network_error"]
    lookup.run(tmp_path, tmp_path / "retry", "musicbrainz", previous=tmp_path / "first")
    assert calls == [1, 2, 2]
