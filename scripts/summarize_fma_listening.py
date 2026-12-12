"""Summarize local blind listening trials without exporting listener or track identifiers."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean, median, stdev

import numpy as np


SCORES = ("intent", "preservation", "naturalness")
ARTIFACTS = ("잡음", "보컬 누출", "어택 손실", "박자 이탈", "기타")
CHOICES = ("A", "B", "tie", "neither")
PAIRED = (*SCORES, "preference")


def _decode(row):
    """Undo the presentation order before comparing choices, ratings and repeats."""
    slots = {side: {"A.wav": "A", "B.wav": "B"}[row["mapping"][side]["file"]] for side in "AB"}
    if (slots["A"] == slots["B"]) != (row["kind"] == "identity"):
        raise ValueError("확인 문항의 파일 배정이 올바르지 않습니다.")
    choice = {"A안": slots["A"], "B안": slots["B"], "차이 없음": "tie", "둘 다 부적합": "neither"}[row["preference"]]
    if row["automatic_tie"]:
        if row["kind"] == "identity" or choice != "tie" or row["ratings"] is not None:
            raise ValueError("자동 동률 기록이 올바르지 않습니다.")
        return choice, None
    scores = {slots[side]: row["ratings"][side] for side in "AB"}
    if any(type(s[k]) is not int or not 1 <= s[k] <= 5 for s in scores.values() for k in SCORES):
        raise ValueError("평가는 1~5점이어야 합니다.")
    return choice, scores


def _difference(choice, scores):
    diff = {k: scores["B"][k] - scores["A"][k] for k in SCORES}
    return {**diff, "preference": int(choice == "B") - int(choice == "A")}


def _song(number, answers):
    rated = [(c, s) for c, s in answers if s is not None]
    result = dict(song_number=number, main=len(answers), rated=len(rated),
                  automatic_ties=len(answers) - len(rated))
    if not rated:
        return result
    result["preference"] = {c: fmean(choice == c for choice, _ in rated) for c in CHOICES}
    result["median"] = {}
    result["artifact_rate"] = {}
    for side in "AB":
        scores = [s[side] for _, s in rated]
        result["median"][side] = {k: median(s[k] for s in scores) for k in SCORES}
        result["artifact_rate"][side] = {a: fmean(a in s["artifacts"] for s in scores) for a in ARTIFACTS}
    diffs = [_difference(*pair) for pair in rated]
    result["B_minus_A"] = {k: median(d[k] for d in diffs) for k in SCORES}
    result["B_minus_A"]["preference"] = fmean(d["preference"] for d in diffs)
    return result


def _bootstrap(songs, groups, draws, seed):
    """Sample clusters with replacement, keeping all songs in each sampled cluster."""
    clusters = defaultdict(list)
    for song, group in zip(songs, groups, strict=True):
        clusters[group].append([song["B_minus_A"][k] for k in PAIRED])
    if len(clusters) < 2:
        return None
    sums = np.array([np.sum(values, axis=0) for values in clusters.values()])
    sizes = np.array([len(values) for values in clusters.values()])
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(sizes), size=(draws, len(sizes)))
    means = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)[:, None]
    intervals = np.percentile(means, [2.5, 97.5], axis=0).T
    return dict(zip(PAIRED, intervals.tolist()))


def summarize(root: Path, *, draws=5000, seed=42, render_failed=None, no_candidate=None):
    if draws < 1 or seed < 0 or any(n is not None and n < 0 for n in (render_failed, no_candidate)):
        raise ValueError("재표집 횟수는 양수, 시드·제외 곡 수는 0 이상이어야 합니다.")
    main, repeats, identities, hashes = {}, {}, {}, {}
    listeners = set()
    for path in sorted((root / "responses").glob("*/*.json")):
        row = json.loads(path.read_text(encoding="utf-8-sig"))
        listener, song = row["participant"], row["song"]
        if listener != path.parent.name or Path(song).name != song or song in ("", ".", ".."):
            raise ValueError("참여자 또는 곡 폴더가 기록과 다릅니다.")
        if hashes.setdefault(song, row["hashes"]) != row["hashes"]:
            raise ValueError("같은 곡에 다른 음원이 섞였습니다.")
        listeners.add(listener)
        target = {"main": main, "repeat": repeats, "identity": identities}[row["kind"]]
        key = listener, song
        if key in target:
            raise ValueError("동일 참여자·곡·문항의 응답이 중복되었습니다.")
        target[key] = _decode(row)
    if not main:
        raise ValueError("본 비교 응답이 없습니다.")
    by_song, by_listener = defaultdict(list), defaultdict(list)
    for (listener, song), pair in main.items():
        by_song[song].append(pair)
        if pair[1] is not None:
            by_listener[listener].append(_difference(*pair))
    checks = [choice == main[key][0] for key, (choice, scores) in repeats.items()
              if key in main and scores is not None and main[key][1] is not None]
    songs, artists = [], []
    for number, name in enumerate(sorted(by_song), 1):
        song = _song(number, by_song[name])
        songs.append(song)
        if song["rated"]:
            manifest = root / name / "manifest.json"
            meta = json.loads(manifest.read_text(encoding="utf-8-sig")) if manifest.is_file() else {}
            artists.append(meta.get("artist_group"))
    rated = [s for s in songs if s["rated"]]
    grouped = all(isinstance(a, str) and a.strip() for a in artists)
    means = {}
    if rated:
        means["preference"] = {k: fmean(s["preference"][k] for s in rated) for k in CHOICES}
        means["B_minus_A"] = {k: fmean(s["B_minus_A"][k] for s in rated) for k in PAIRED}
        for field, labels in (("median", SCORES), ("artifact_rate", ARTIFACTS)):
            means[field] = {side: {k: fmean(s[field][side][k] for s in rated) for k in labels}
                            for side in "AB"}
        means["songs_intent_and_preservation_ge4"] = {
            side: sum(min(s["median"][side][k] for k in ("intent", "preservation")) >= 4 for s in rated)
            for side in "AB"
        }
    dispersion = None
    if len(by_listener) > 1:
        dispersion = {k: stdev(fmean(d[k] for d in ds) for ds in by_listener.values()) for k in PAIRED}
    return dict(
        listeners=len(listeners), listeners_with_ratings=len(by_listener), songs=songs,
        rated_songs=len(rated), render_failed=render_failed, no_candidate=no_candidate,
        controls=dict(identity=len(identities), identity_ties=sum(c == "tie" for c, _ in identities.values()),
                      repeat=len(repeats), repeat_comparable=len(checks), repeat_agree=sum(checks)),
        song_weighted=means, listener_sd_B_minus_A=dispersion,
        bootstrap=dict(draws=draws, seed=seed, artist_groups=len(set(artists)) if grouped else None,
                       song_ci95=_bootstrap(rated, range(len(rated)), draws, seed),
                       artist_ci95=_bootstrap(rated, artists, draws, seed) if grouped else None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New JSON file. Defaults to standard output.")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--render-failed", type=int)
    parser.add_argument("--no-candidate", type=int)
    args = parser.parse_args()
    try:
        report = summarize(args.experiment, draws=args.draws, seed=args.seed,
                           render_failed=args.render_failed, no_candidate=args.no_candidate)
        text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(text + "\n")
        else:
            print(text)
    except FileExistsError:
        parser.error("출력 파일이 이미 있습니다. 새 파일명을 사용하세요.")
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        parser.error("실험 폴더·출력 경로·인자와 응답 형식, 중복 또는 음원 변경 여부를 확인하세요.")


if __name__ == "__main__":
    main()
