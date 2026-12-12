"""Paired remix checks on local MUSDB18-HQ or aligned four-stem WAV folders."""

import argparse
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from music_popularity.fma.common import artifact_path, new_directory, write_json
from music_popularity.fma.editing import workers
from music_popularity.fma.editing.render import Effect, apply_effect
from music_popularity.fma.editing.source import Audio
from music_popularity.fma.editing.stems import FOUR_PARTS, rms, separated_stems, uploaded_stems


def read_case(folder):
    """Read just the center 30 s, even for full-length masters above the GUI file limit."""
    files = {part: folder / f"{part}.wav" for part in FOUR_PARTS}
    if (folder / "mixture.wav").exists():
        files["mixture"] = folder / "mixture.wav"
    info = sf.info(files["drums"])
    rate = info.samplerate
    if info.channels not in (1, 2) or rate > 384000 or info.frames < 29 * rate:
        raise ValueError("29초 이상의 모노 또는 스테레오 WAV가 필요합니다.")
    offset = max(0, round((info.frames - 30 * rate) / 2))
    sources = {}
    for key, path in files.items():
        with sf.SoundFile(path) as stream:
            if (stream.samplerate, stream.channels, len(stream)) != (rate, info.channels, info.frames):
                raise ValueError(f"{key}의 샘플레이트·길이·채널이 다릅니다.")
            stream.seek(offset)
            sources[key] = stream.read(30 * rate, dtype="float32", always_2d=True)
    mixture = sources.pop("mixture", None)
    audio = Audio(sum(sources.values()) if mixture is None else mixture, rate)
    tracks = {key: audio.with_pcm(pcm).wav() for key, pcm in sources.items()}
    return uploaded_stems(audio, tracks), offset


def onset_check(reference, estimate, rate):
    """Compare positive changes of 5 ms RMS using a ±100 ms lag search."""
    step = round(rate * 0.005)
    frames = len(reference) // step
    envelopes = []
    for part in (reference, estimate):
        segments = part[:frames * step].reshape(frames, -1)
        levels = np.sqrt(np.mean(np.square(segments, dtype=np.float64), axis=1))
        envelope = np.maximum(np.diff(levels), 0)
        norm = np.linalg.norm(envelope)
        if norm < 1e-8:
            return dict(onset_lag_ms=None, onset_similarity=None)
        envelopes.append(envelope / norm)
    correlation = np.correlate(envelopes[1], np.pad(envelopes[0], 20), "valid")
    # Positive lag means a later attack in the estimated part.
    lag = int(np.argmax(correlation)) - 20
    return dict(onset_lag_ms=1000 * lag * step / rate, onset_similarity=correlation.max())


def evaluate(truth, backend, args, effect, expected):
    audio = truth.audio
    start, end = args.start, args.end
    first, last = round(start * audio.rate), round(end * audio.rate)
    window = slice(first, last)
    before = time.perf_counter()
    estimate = separated_stems(audio, backend, args.device, lambda state, message: None)
    seconds = time.perf_counter() - before
    estimate.ensure_active(args.target, start, end)
    part = estimate.part(args.target)
    edited = apply_effect(audio, effect, start, end, part)
    bypass = apply_effect(audio, Effect("gain", 0), start, end, part)
    if not np.array_equal(bypass.pcm, audio.pcm):
        raise ValueError("0 dB 재합성이 원본과 다릅니다.")
    for track in (expected, edited):
        if (not np.array_equal(track.pcm[:first], audio.pcm[:first])
                or not np.array_equal(track.pcm[last:], audio.pcm[last:])):
            raise ValueError("편집 구간 밖의 신호가 달라졌습니다.")
    change = expected.pcm[window] - audio.pcm[window]
    error = edited.pcm[window] - expected.pcm[window]
    if rms(change) < 1e-7:
        raise ValueError("정답 변경분이 너무 작아 오차 비율이 정의되지 않습니다.")
    target = truth.part(args.target)[window]
    # A projection on another part can reflect correlated playing as well as leakage.
    projection = {}
    for name, pcm in truth.parts.items():
        if name != args.target:
            protected = pcm[window]
            energy = rms(protected) ** 2
            projection[name] = (abs(np.mean(error * protected, dtype=np.float64)) / energy
                                if energy > 1e-12 else None)
    return dict(
        seconds=seconds, diagnostics=estimate.diagnostics, context_unchanged=True, bypass_exact=True,
        target_error_ratio=rms(part[window] - target) / rms(target),
        change_error_ratio=rms(error) / rms(change),
        channel_error_rms=[rms(channel) for channel in error.T],
        protected_projection=projection, **onset_check(target, part[window], audio.rate),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test", "local"), required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--run", required=True, help="New directory name under runs/")
    parser.add_argument("--target", choices=FOUR_PARTS, default="drums")
    parser.add_argument("--gain-db", type=float, default=1.5)
    parser.add_argument("--start", type=float, default=5)
    parser.add_argument("--end", type=float, default=25)
    parser.add_argument("--backends", nargs="+", choices=("htdemucs", "scnet"),
                        default=["htdemucs", "scnet"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (0 < abs(args.gain_db) <= 3 and 0 <= args.start < args.end <= 30
            and args.end - args.start >= 0.4 and args.count > 0):
        parser.error("양수 표본 수, 0.4초 이상 구간, 0을 제외한 ±3 dB 이내 게인을 지정하세요.")
    base = args.root if args.split == "local" else args.root / args.split
    if not base.is_dir():
        parser.error(f"평가 경로를 찾을 수 없습니다. {base}")
    cases = [base] if (base / "drums.wav").is_file() else sorted(p for p in base.iterdir() if p.is_dir())
    if not cases:
        parser.error("평가할 곡 폴더가 없습니다.")
    np.random.default_rng(args.seed).shuffle(cases)
    effect = Effect("gain", args.gain_db)
    records = []
    destination = artifact_path("runs", args.run)
    with new_directory(destination) as out:
        for folder in cases[:args.count]:
            row = dict(track=folder.name, results={})
            records.append(row)
            try:
                truth, offset = read_case(folder)
                truth.ensure_active(args.target, args.start, args.end)
                expected = apply_effect(truth.audio, effect, args.start, args.end, truth.part(args.target))
                row.update(offset=offset, rate=truth.audio.rate, channels=truth.audio.pcm.shape[1],
                           frames=len(truth.audio.pcm), alignment=truth.diagnostics)
            except (OSError, ValueError, RuntimeError) as exc:
                row["error"] = str(exc)
                continue
            for name in args.backends:
                print(f"{len(records)}/{min(args.count, len(cases))} {name}", flush=True)
                try:
                    row["results"][name] = evaluate(truth, name, args, effect, expected)
                except (OSError, ValueError, RuntimeError) as exc:
                    row["results"][name] = {"error": str(exc)}
        paired = [row for row in records if all("seconds" in row["results"].get(name, {})
                                                for name in args.backends)]
        summary = dict(split=args.split, seed=args.seed, device=args.device, target=args.target,
                       effect=asdict(effect), start=args.start, end=args.end, requested=args.count,
                       available=len(cases), attempted=len(records), paired=len(paired), backends={})
        for name in args.backends:
            stats = {"version": workers.version(name),
                     "completed": sum("seconds" in row["results"].get(name, {}) for row in records)}
            for key in ("change_error_ratio", "target_error_ratio", "onset_similarity", "seconds"):
                values = [row["results"][name][key] for row in paired]
                valid = [value for value in values if value is not None]
                stats[key] = dict(n=len(valid), paired_median=np.median(valid) if valid else None)
            summary["backends"][name] = stats
        write_json(out / "summary.json", summary)
        write_json(out / "tracks.json", records)
    print(destination / "summary.json")
    if not paired:
        raise SystemExit("공통으로 평가 가능한 곡이 없습니다. tracks.json을 확인하세요.")


if __name__ == "__main__":
    main()
