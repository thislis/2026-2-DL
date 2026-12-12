"""Run offline drum replacement or one round of a paired listening study."""

import argparse
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.signal import resample_poly

from music_popularity.artifacts import new_directory
from music_popularity.fma.common import file_hash, write_json
from music_popularity.fma.editing.compare import paired_predictions
from music_popularity.fma.editing.measure import match_loudness
from music_popularity.fma.editing.research import (
    drum_region, midi_drums, preference_edit, preference_round, replace_drums,
)
from music_popularity.fma.editing.source import Audio, read_audio
from music_popularity.fma.editing.stems import uploaded_stems
from music_popularity.fma.preprocessing.schema import DEFAULTS


def arguments():
    parser = argparse.ArgumentParser(description="드럼 스템 교체와 선호 기반 편집 연구")
    common = argparse.ArgumentParser(add_help=False)
    for name in ("mix", "drums", "rest", "output"):
        common.add_argument("--" + name, type=Path, required=True)
    common.add_argument("--clip-start", type=float, default=0, help="원곡에서 분석할 시작 초")
    common.add_argument("--start", type=float, default=0, help="분석 구간 안의 편집 시작 초")
    common.add_argument("--genre", default="unknown")
    common.add_argument("--target-genre", help="같은 음원에 다른 장르를 대입해 2×2 비교 추가")
    common.add_argument("--bundle", type=Path, default=Path("models/fma/fusion-s42"))
    common.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    commands = parser.add_subparsers(dest="task", required=True)
    drum = commands.add_parser("drums", parents=[common], help="4/4 한두 마디 드럼 교체")
    drum.add_argument("--bpm", type=float, required=True)
    drum.add_argument("--bars", type=int, choices=(1, 2), default=1)
    source = drum.add_mutually_exclusive_group(required=True)
    source.add_argument("--loop", type=Path)
    source.add_argument("--midi", type=Path)
    source.add_argument("--stable-audio", type=Path, help="사용 권한이 있는 로컬 Small-Music 폴더")
    drum.add_argument("--stable-python", type=Path, help="별도 Stable Audio 3 환경의 Python 경로")
    drum.add_argument("--prompt", help="목표 드럼 연주 설명")
    drum.add_argument("--seed", type=int, default=42)
    drum.add_argument("--sample", action="append", default=[], metavar="NOTE=FILE")
    prefer = commands.add_parser("prefer", parents=[common], help="쌍별 선호에 따른 드럼 레벨·EQ 탐색")
    prefer.add_argument("--end", type=float, help="분석 구간 안의 편집 종료 초")
    prefer.add_argument("--method", choices=("gp", "grid"), default="gp")
    prefer.add_argument("--seed", type=int, default=42)
    prefer.add_argument("--answers", default="", help="순서대로 이전 선택을 입력합니다. 예: AB=A")
    return parser.parse_args()


def inpaint_drums(stems, args, first, stop):
    """Pass only the drum context into an isolated, local Stable Audio process."""
    if not args.stable_python or not args.stable_python.is_file():
        raise ValueError("--stable-python에 별도 환경의 Python 경로를 지정하세요.")
    if not args.prompt or not args.prompt.strip() or not 0 <= args.seed < 2**32:
        raise ValueError("--prompt로 드럼 연주를 설명하고 0 이상 2³² 미만의 시드를 지정하세요.")
    root = args.stable_audio.resolve()
    names = ("model_config.json", "model.safetensors", "t5gemma/config.json",
             "t5gemma/tokenizer.json", "t5gemma/model.safetensors")
    for name in names:
        if not (root / name).is_file():
            raise ValueError(f"Stable Audio 로컬 파일이 필요합니다. {name}")
    rate = stems.audio.rate
    job = dict(prompt=f"{args.prompt.strip()}, drums only, {args.bpm:g} BPM, 4/4",
               seed=args.seed, steps=8, device=args.device,
               start=first / rate, end=stop / rate)
    drums = resample_poly(stems.part("drums"), 44100, rate, axis=0)
    if drums.shape[1] == 1:
        drums = np.repeat(drums, 2, axis=1)
    worker = Path(__file__).resolve().with_name("fma_stable_audio_worker.py")
    # Keep the venv interpreter path intact, even when it is a symlink.
    command = [str(args.stable_python.absolute()), "-I", str(worker)]
    with TemporaryDirectory(prefix="fma-drums-") as folder:
        path = Path(folder)
        np.save(path / "drums.npy", drums, allow_pickle=False)
        try:
            subprocess.run(command, cwd=path, check=True, timeout=1800,
                           input=json.dumps(dict(root=str(root), **job)).encode())
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("Stable Audio가 30분 안에 생성하지 못했습니다.") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError("Stable Audio 생성 실패. 워커 오류와 모델 파일을 확인하세요.") from exc
        generated = np.load(path / "generated.npy", allow_pickle=False)
    if generated.shape != drums.shape or not np.isfinite(generated).all():
        raise ValueError("Stable Audio의 길이, 채널 또는 샘플 값이 잘못되었습니다.")
    if stems.audio.pcm.shape[1] == 1:
        generated = generated.mean(axis=1, keepdims=True)
    # Return to the native timeline before cropping to avoid fractional-frame shifts.
    loop = Audio(resample_poly(generated, rate, 44100, axis=0)[first:stop], rate)
    job["hashes"] = {name: file_hash(root / name) for name in names}
    return loop, {"stable_audio_3_small_music": job}


def render_loop(stems, args):
    audio = stems.audio
    first, stop = drum_region(audio, args.start, args.bpm, args.bars)
    if args.sample and not args.midi:
        raise ValueError("--sample은 --midi와 함께 사용하세요.")
    if args.stable_audio:
        loop, provenance = inpaint_drums(stems, args, first, stop)
    elif args.loop:
        loop = read_audio(args.loop, 0, min_seconds=0, duration=(stop - first + 1) / audio.rate)
        provenance = {"loop": file_hash(args.loop)}
    else:
        kit = {}
        for item in args.sample:
            note, filename = item.split("=", 1)
            if not 0 <= int(note) <= 127 or int(note) in kit:
                raise ValueError("샘플 번호는 중복 없이 0–127 사이로 지정하세요.")
            kit[int(note)] = Path(filename)
        loop = midi_drums(args.midi, kit, audio, args.bpm, args.bars)
        provenance = {"midi": file_hash(args.midi), "kit": {n: file_hash(p) for n, p in kit.items()}}
    changed, check = replace_drums(stems, loop, args.start, args.bpm, args.bars)
    return {"replacement": changed}, {**check, **provenance}


def render_pair(stems, args):
    end = stems.audio.duration if args.end is None else args.end
    if not 0 <= args.start < end <= stems.audio.duration:
        raise ValueError("드럼을 비교할 구간을 확인하세요.")
    settings = preference_round(args.answers, args.method, args.seed)
    names = ["A", "B"] if len(settings) == 2 else ["selected"]
    edits = {name: preference_edit(stems, args.start, end, gain, eq)
             for name, (gain, eq) in zip(names, settings)}
    report = dict(start=args.start, end=end, method=args.method, seed=args.seed,
                  answers=args.answers, gain_and_bell_db=dict(zip(names, settings)), bell_hz=2500)
    return edits, report


def research_predictions(bundle, genre, target_genre, tracks, versions):
    """Keep the primary comparison at one label, optionally cross both audio and label."""
    for name in (genre, target_genre):
        if name is not None and name != "unknown" and name not in bundle.genre_vocab:
            raise ValueError(f"모델에 등록된 장르 또는 unknown을 지정하세요. 입력값 {name!r}")
    if target_genre is not None and bundle.genre_vocab.get(genre, 0) == bundle.genre_vocab.get(target_genre, 0):
        raise ValueError("목표 장르는 원곡과 다른 장르로 지정하세요.")
    source = paired_predictions(bundle, genre, tracks)
    if target_genre is None:
        return {"predictions": source}
    target = paired_predictions(bundle, target_genre, tracks)
    output = "expected_grade" if bundle.kind == "stanine" else "predicted_log_listens"
    xg, xh = source[0][output], target[0][output]
    effects = {}
    for name, before, after in zip(versions, source, target, strict=True):
        if (before["clip_hash"], before["valid_samples"]) != (after["clip_hash"], after["valid_samples"]):
            raise ValueError("장르 비교에서 입력 음원 또는 유효 길이가 바뀌었습니다.")
        if name == "original":
            continue
        yg, yh = before[output], after[output]
        effects[name] = dict(audio=yg - xg, label=xh - xg, audio_at_target=yh - xh,
                             interaction=(yh - xh) - (yg - xg), total=yh - xg)
    return dict(predictions=source, genre_comparison=dict(
        source_genre=genre, target_genre=target_genre, output=output,
        target_predictions=target, effects=effects,
    ))


def main(args):
    audio = read_audio(args.mix, args.clip_start)
    files = {}
    for name, path in (("drums", args.drums), ("rest", args.rest)):
        if path.stat().st_size > DEFAULTS["max_upload_bytes"]:
            raise ValueError("스템 크기는 각 100 MiB 이하여야 합니다.")
        files[name] = path.read_bytes()
    stems = uploaded_stems(audio, files)
    with new_directory(args.output) as folder:
        edits, details = render_loop(stems, args) if args.task == "drums" else render_pair(stems, args)
        versions = {"original": stems.audio, **edits}
        tracks, levels = match_loudness(list(versions.values()))
        manifest = json.loads((args.bundle / "bundle.json").read_text(encoding="utf-8"))
        if manifest.get("kind") == "stanine":
            from music_popularity.fma.stanine_inference import load_bundle
        else:
            from music_popularity.fma.inference.bundle import load_bundle
        bundle = load_bundle(args.bundle, args.device)
        results = research_predictions(bundle, args.genre, args.target_genre, tracks, versions)
        for name, track in zip(versions, tracks):
            (folder / (name + ".wav")).write_bytes(track.wav())
        write_json(folder / "research.json", dict(
            task=args.task, details=details, source_hash=file_hash(args.mix),
            stems=stems.diagnostics, rate=audio.rate, clip_start=audio.start,
            genre=args.genre, model_hash=bundle.model_hash, versions=list(versions),
            levels=levels, **results,
        ))
    print(args.output)


if __name__ == "__main__":
    try:
        main(arguments())
    except (OSError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"편집 연구 중단 · {exc}") from exc
