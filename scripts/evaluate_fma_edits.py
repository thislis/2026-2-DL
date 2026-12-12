"""Reproduce the validation pilot in docs/audio-editing/evaluation-protocol.md."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from music_popularity.fma.common import artifact_path, file_hash, new_directory, write_json
from music_popularity.fma.editing.compare import Request, compare, paired_predictions
from music_popularity.fma.editing.measure import match_loudness
from music_popularity.fma.editing.propose import manual_observation, observe
from music_popularity.fma.editing.render import Effect, apply_effect
from music_popularity.fma.editing.source import read_audio
from music_popularity.fma.inference import service
from music_popularity.fma.inference.bundle import load_bundle


GENRES = ("Electronic", "Experimental", "Folk", "Hip-Hop", "Pop", "Rock")


def sample(frame, seed, per_genre):
    """Freeze a unique-artist sample before any predictions or audio checks."""
    eligible = frame.loc[
        frame.split.eq("validation") & frame.artist_id.notna()
        & ~frame.license.str.contains("no[ -]?deriv", case=False, na=True)
    ].sort_values("track_id").sample(frac=1, random_state=seed)
    used, chosen = set(), []
    for genre in GENRES:
        rows = eligible.loc[eligible.genre.eq(genre) & ~eligible.artist_id.isin(used)]
        rows = rows.drop_duplicates("artist_id").head(per_genre)
        used.update(rows.artist_id)
        chosen.extend(rows.itertuples(index=False))
    return chosen


def controls(audio, bundle, genre, clip, cache):
    """A format round-trip, a zero edit and two strictly constant gain controls."""
    dry = read_audio(audio.wav(), segment_start=0)
    zero = apply_effect(dry, Effect("gain", 0), 0, dry.duration)
    error = float(np.max(np.abs(zero.pcm - audio.pcm)))
    original = service.predict_clip(bundle, clip)
    repacked, = paired_predictions(bundle, genre, [zero], cache=cache)
    drift = abs(original["predicted_log_listens"] - repacked["predicted_log_listens"])
    if error > 1e-6 or drift > 1e-5 or clip.clip_hash != repacked["clip_hash"]:
        raise ValueError("무처리 왕복 신호 또는 모델 출력이 달라졌습니다.")
    gain_trials = [audio] + [audio.with_pcm(audio.pcm * 10 ** (db / 20)) for db in (-1.5, 1.5)]
    matched, levels = match_loudness(gain_trials)
    raw = paired_predictions(bundle, genre, gain_trials, cache=cache)
    corrected = paired_predictions(bundle, genre, matched, cache=cache)
    return dict(pcm_error=error, noop_error=drift, gain_levels=levels,
                gain_raw=[p["delta"] for p in raw[1:]],
                gain_matched=[p["delta"] for p in corrected[1:]])


def evaluate(row, bundle, goal, method, output):
    path = Path(row.audio_path)
    if file_hash(path) != row.source_hash:
        raise ValueError("음원 해시가 목록과 다릅니다.")
    audio = read_audio(path, segment_start=0)
    clip = service.prepare_clip(path, bundle, segment_start=0, genre=row.genre)
    if clip.valid_samples != row.valid_samples:
        raise ValueError("유효 샘플 수가 목록과 다릅니다.")
    cache = {}
    output.update(controls(audio, bundle, row.genre, clip, cache))
    explanations = None
    if method == "xai":
        methods = [name for name in ("group-shap", "gradcam") if name in bundle.methods]
        explanations = service.explain_clip(bundle, clip, methods)
        output["xai"] = {
            name: {key: result[key] for key in ("status", "converged", "all_zero") if key in result}
            for name, result in explanations["methods"].items()
        }
    started = time.perf_counter()
    observations = observe(audio, explanations)
    output["observations"] = [asdict(item) for item in observations]
    output["observe_seconds"] = time.perf_counter() - started
    if method in ("auto", "xai"):
        item = observations[0] if observations else None
        output["goal"] = item.band if item else None
    else:
        item = manual_observation(audio, 0, audio.duration, goal)
        if method == "fixed" and item:
            item = replace(item, frequency=4500.0 if goal == "high" else 300.0)
    if item is None:
        output["status"] = "no_observation"
        return
    request = Request(item.band, item.start, item.end, observation=item)
    # Start with the same cold request cache that a new GUI comparison would have.
    result = compare(audio, request, bundle, row.genre, source_hash=row.source_hash)
    output["comparison"] = result.record
    if not result.tracks:
        output["status"] = "no_variant"
        return
    raw = paired_predictions(bundle, row.genre, result.raw, cache=cache)
    output["raw_delta"] = [p["delta"] for p in raw[1:]]
    output["matched_delta"] = [p["delta"] for p in result.record["predictions"][1:]]
    output["status"] = "completed"


def distribution(values):
    if not values:
        return None
    return dict(n=len(values), median=np.median(values), p95=np.percentile(values, 95),
                maximum=max(values))


def summarize(records):
    passed = [row for row in records if row["status"] == "completed"]
    comparisons = [row["comparison"] for row in passed]
    times = [c["elapsed_seconds"] for c in comparisons]
    available = [row for row in records if "observations" in row]
    summary = dict(
        attempted=len(records), artists=len({row["artist_id"] for row in records}),
        analyzed=len(available), automatic_hits=sum(bool(row["observations"]) for row in available),
        observations=sum(len(row["observations"]) for row in available),
        completed=len(passed), both_directions=sum(len(c["variants"]) == 2 for c in comparisons),
        first_seconds=times[0] if times else None, repeat_seconds=distribution(times[1:]),
        observe_seconds=distribution([row["observe_seconds"] for row in available]),
        max_peak_dbtp=max((v["peak_dbtp"] for c in comparisons for v in c["levels"]), default=None),
        loudness_gap_lu=distribution([abs(v["lufs"] - c["levels"][0]["lufs"])
                                     for c in comparisons for v in c["levels"][1:]]),
    )
    for name in ("pcm_error", "noop_error"):
        summary[name] = distribution([row[name] for row in records if name in row])
    for name in ("gain_raw", "gain_matched", "raw_delta", "matched_delta"):
        summary["abs_" + name] = distribution([abs(v) for row in records for v in row.get(name, [])])
    if summary["abs_gain_matched"]:
        floor = max(1e-5, summary["abs_gain_matched"]["p95"])
        summary["control_floor"] = floor
        summary["above_floor"] = sum(abs(v) > floor for row in passed for v in row["matched_delta"])
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="New directory name under runs/")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/fma-medium-v1/manifest.parquet"))
    parser.add_argument("--bundle", type=Path, default=Path("models/fma/fusion-s42"))
    parser.add_argument("--method", choices=["manual", "fixed", "auto", "xai"], default="manual")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-genre", type=int, default=4)
    args = parser.parse_args()
    if args.per_genre <= 0:
        parser.error("--per-genre must be positive")
    torch.set_num_threads(2)
    bundle = load_bundle(args.bundle, "cpu")
    digest = file_hash(args.manifest)
    if bundle.metadata.get("dataset_sha256") != digest:
        parser.error("평가 목록과 모델의 데이터셋 해시가 다릅니다.")
    rows = sample(pd.read_parquet(args.manifest), args.seed, args.per_genre)
    if not rows:
        parser.error("검증 가능한 곡이 없습니다.")
    destination = artifact_path("runs", args.run)
    records = []
    started = time.perf_counter()
    with new_directory(destination) as out, threadpool_limits(limits=2):
        for index, row in enumerate(rows):
            goal = ("high", "low_mid")[index % 2]
            record = dict(track_id=row.track_id, artist_id=row.artist_id, genre=row.genre, goal=goal)
            try:
                evaluate(row, bundle, goal, args.method, record)
            except (ValueError, OSError, RuntimeError) as exc:
                record.update(status="failed", error=str(exc))
            records.append(record)
            print(f"{index + 1}/{len(rows)} {row.track_id} {record['status']}", flush=True)
        summary = summarize(records)
        summary.update(model=bundle.model_id, model_hash=bundle.model_hash, device=bundle.device,
                       dataset=bundle.metadata["dataset"], manifest_hash=digest, split="validation",
                       per_genre=args.per_genre, seed=args.seed, method=args.method,
                       total_seconds=time.perf_counter() - started)
        write_json(out / "tracks.json", records)
        write_json(out / "summary.json", summary)
    print(destination / "summary.json")
    if not summary["completed"]:
        raise SystemExit("완료된 비교가 없습니다. tracks.json의 결과를 확인하세요.")


if __name__ == "__main__":
    main()
