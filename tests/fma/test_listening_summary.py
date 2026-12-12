import json

import pytest

from scripts.summarize_fma_listening import summarize


def _synthetic(root, listener, song, preference, *, kind="main", slots="AB", automatic=False):
    folder = root / "responses" / listener
    folder.mkdir(parents=True, exist_ok=True)
    scores = {slot: dict(intent=i, preservation=i, naturalness=i, artifacts=["잡음"] if i == 2 else [])
              for slot, i in (("A", 2), ("B", 5))}
    row = dict(
        participant=listener, song=song, note="private-note", kind=kind, automatic_tie=automatic,
        hashes={"original.wav": "private-hash"}, preference=preference,
        mapping={side: {"file": slot + ".wav", "method": "private-method"} for side, slot in zip("AB", slots)},
        ratings=None if automatic else {side: scores[slot] for side, slot in zip("AB", slots)},
    )
    (folder / f"{len(list(folder.iterdir()))}.json").write_text(json.dumps(row), encoding="utf-8")


def test_song_weights_blind_mapping_and_controls(tmp_path):
    for listener in ("private-1", "private-2", "private-3"):
        _synthetic(tmp_path, listener, "private-track1", "B안", slots="BA")
    _synthetic(tmp_path, "private-1", "private-track2", "B안")
    _synthetic(tmp_path, "private-1", "private-track1", "A안", kind="repeat")
    _synthetic(tmp_path, "private-1", "private-track2", "차이 없음", kind="identity", slots="BB")
    _synthetic(tmp_path, "private-1", "private-track3", "차이 없음", automatic=True)
    report = summarize(tmp_path, draws=100)
    assert "private-" not in json.dumps(report)
    assert report["controls"] == dict(identity=1, identity_ties=1, repeat=1, repeat_comparable=1, repeat_agree=1)
    assert report["rated_songs"] == 2 and report["songs"][-1]["automatic_ties"] == 1
    assert report["song_weighted"]["preference"] == dict(A=.5, B=.5, tie=0, neither=0)
    assert report["song_weighted"]["B_minus_A"]["intent"] == 3
    assert report["song_weighted"]["artifact_rate"]["A"]["잡음"] == 1
    assert report["bootstrap"]["song_ci95"]["preference"] == [-1, 1]
    assert report["bootstrap"]["artist_ci95"] is None
    assert report["listener_sd_B_minus_A"]["preference"] > 0
    assert report == summarize(tmp_path, draws=100)


def test_cluster_bootstrap_and_rejections(tmp_path):
    for i, choice in enumerate(("차이 없음", "둘 다 부적합", "B안")):
        song = tmp_path / str(i)
        song.mkdir()
        (song / "manifest.json").write_text(json.dumps({"artist_group": f"private-{i // 2}"}))
        _synthetic(tmp_path, "private-1", song.name, choice)
    report = summarize(tmp_path, draws=100, no_candidate=2)
    assert report["bootstrap"]["artist_groups"] == 2
    assert report["bootstrap"]["artist_ci95"]["preference"] == [0, 1]
    assert report["song_weighted"]["preference"]["neither"] == pytest.approx(1 / 3)
    assert report["render_failed"] is None and report["no_candidate"] == 2
    assert "private-" not in json.dumps(report)
    _synthetic(tmp_path, "private-1", "0", "A안")
    with pytest.raises(ValueError, match="중복"):
        summarize(tmp_path)


def test_automatic_tie_only(tmp_path):
    _synthetic(tmp_path, "private-1", "private-track", "차이 없음", automatic=True)
    report = summarize(tmp_path)
    assert report["song_weighted"] == {}
    assert report["bootstrap"]["song_ci95"] is None
    assert report["listeners_with_ratings"] == 0
