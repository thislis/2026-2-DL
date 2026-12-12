"""Re-render the first eligible edit from each of two evaluate_fma_edits runs."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from music_popularity.fma.common import file_hash, load_json, new_directory, write_json
from music_popularity.fma.editing.compare import pcm_hash
from music_popularity.fma.editing.listening import FILES
from music_popularity.fma.editing.measure import match_loudness
from music_popularity.fma.editing.render import Effect, apply_effect
from music_popularity.fma.editing.source import read_audio


GOALS = {"high": ("shelf", "고역의 밝기"), "low_mid": ("bell", "저중역의 비중")}


def _run(folder, digest):
    summary = load_json(folder / "summary.json")
    if summary["manifest_hash"] != digest or summary["split"] != "validation":
        raise ValueError("검증 목록과 평가에 사용한 목록이 다릅니다.")
    rows = load_json(folder / "tracks.json")
    indexed = {row["track_id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("한 실행에 같은 곡이 여러 번 포함되어 있습니다.")
    return summary, indexed


def _check(rows, source, summaries):
    if not all(rows) or source is None:
        return "missing"
    if any(row["status"] != "completed" for row in rows):
        return "incomplete"
    reports = [row["comparison"] for row in rows]
    if any(row["artist_id"] != source.artist_id or row["genre"] != source.genre
           or report["genre"] != source.genre or report["source_hash"] != source.source_hash
           for row, report in zip(rows, reports)):
        return "source_mismatch"
    if any(report["model_id"] != summary["model"] or report["model_hash"] != summary["model_hash"]
           for report, summary in zip(reports, summaries)) or any(
            reports[0][key] != reports[1][key] for key in ("model_id", "model_hash", "preprocess_hash")):
        return "model_mismatch"
    goal = rows[0]["goal"]
    if goal not in GOALS or any(row["goal"] != goal or report["request"]["goal"] != goal
                                for row, report in zip(rows, reports)):
        return "goal_mismatch"
    if any(report["request"]["target"] != "mix" or report["request"]["protect_vocals"]
           or report["ramp_ms"] != 30 for report in reports):
        return "unsupported_edit"
    if any(not report["variants"] for report in reports):
        return "missing_variant"
    effects = [Effect(**report["variants"][0]["effect"]) for report in reports]
    if any(effect.kind != GOALS[goal][0] or not 0 < abs(effect.gain_db) <= 3 for effect in effects):
        return "unsupported_edit"
    direction = np.sign(effects[0].gain_db)
    if any(np.sign(effect.gain_db) != direction or report["request"]["direction"] not in (0, direction)
           for effect, report in zip(effects, reports)):
        return "direction_mismatch"
    return None


def _render(rows, source):
    path = Path(source.audio_path)
    if file_hash(path) != source.source_hash:
        raise ValueError("원본 파일이 변경되었습니다.")
    audio = read_audio(path, segment_start=0)
    digest = pcm_hash(audio)
    tracks = [audio]
    for row in rows:
        report = row["comparison"]
        if (report["source_pcm"] != digest or report["baseline_pcm"] != digest
                or report["start_frame"] != 0 or report["rate"] != audio.rate
                or (report["frames"], report["channels"]) != audio.pcm.shape):
            raise ValueError("평가와 같은 원본 구간을 재현할 수 없습니다.")
        request = report["request"]
        effect = Effect(**report["variants"][0]["effect"])
        edited = apply_effect(audio, effect, request["start"], request["end"])
        # Early evaluation runs recorded the input hash only.
        if "raw_pcm" in report and pcm_hash(edited) != report["raw_pcm"][1]:
            raise ValueError("평가와 같은 편집 결과를 재현할 수 없습니다.")
        tracks.append(edited)
    matched, _ = match_loudness(tracks)
    return matched


def prepare(left, right, output, manifest):
    digest = file_hash(manifest)
    summaries, runs = zip(_run(left, digest), _run(right, digest))
    methods = {slot: summary["method"] for slot, summary in zip("AB", summaries)}
    frame = pd.read_parquet(manifest)
    eligible = frame.loc[frame.split.eq("validation") & frame.artist_id.notna()
                         & ~frame.license.str.contains("no[ -]?deriv", case=False, na=True)]
    sources = eligible.set_index("track_id", verify_integrity=True)
    ids = sorted(runs[0].keys() | runs[1].keys())
    reasons, mismatches = Counter(), Counter()
    groups = {}
    prepared = ties = 0
    with new_directory(output) as out:
        for track_id in ids:
            rows = [run.get(track_id) for run in runs]
            source = sources.loc[track_id] if track_id in sources.index else None
            reason = _check(rows, source, summaries)
            if reason:
                reasons[reason] += 1
                if reason == "goal_mismatch":
                    mismatches[f"{rows[0]['goal']}/{rows[1]['goal']}"] += 1
                continue
            try:
                tracks = _render(rows, source)
            except (OSError, ValueError, RuntimeError):
                reasons["render_failed"] += 1
                continue
            if np.array_equal(tracks[1].pcm, tracks[2].pcm):
                ties += 1
                continue
            prepared += 1
            folder = out / f"song-{prepared:03d}"
            folder.mkdir()
            for filename, audio in zip(FILES, tracks):
                (folder / filename).write_bytes(audio.wav())
            requests = [row["comparison"]["request"] for row in rows]
            gain = rows[0]["comparison"]["variants"][0]["effect"]["gain_db"]
            goal = GOALS[rows[0]["goal"]][1] + (" 줄이기" if gain < 0 else " 늘리기")
            artist = groups.setdefault(source.artist_id, f"group-{len(groups) + 1:03d}")
            write_json(folder / "manifest.json", dict(
                methods=methods, artist_group=artist, goal=goal,
                start=min(r["start"] for r in requests), end=max(r["end"] for r in requests)))
        report = dict(methods=methods, attempted=len(ids), prepared=prepared, automatic_ties=ties,
                      deferred=sum(reasons.values()), reasons=dict(reasons), goal_mismatches=dict(mismatches))
        write_json(out / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("left", "right", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/fma-medium-v1/manifest.parquet"))
    args = parser.parse_args()
    summary = prepare(args.left, args.right, args.output, args.manifest)
    print(summary)


if __name__ == "__main__":
    main()
