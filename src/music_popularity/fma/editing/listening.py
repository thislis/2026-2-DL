"""Reproducible blind listening trials. No original filenames reach the player."""

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile

import numpy as np

from .measure import match_loudness
from .source import read_audio


FILES = ("original.wav", "A.wav", "B.wav")
DEFAULT_GOAL = "곡 작업에 사용하고 싶은 소리를 골라 주세요."


@dataclass(frozen=True)
class Trial:
    folder: Path
    kind: str
    sides: tuple[int, int]


def schedule(root, listener):
    """Balance A/B assignment, then insert one repeat and one identity control."""
    if not re.fullmatch(r"[a-zA-Z0-9_-]{2,32}", listener):
        raise ValueError("참여 코드는 영문·숫자·밑줄·하이픈으로 2~32자까지 입력하세요.")
    songs = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or folder.name == "responses":
            continue
        files = [folder / name for name in FILES]
        if not any(path.exists() for path in files):
            continue
        if folder.is_symlink() or any(not path.is_file() or path.is_symlink() for path in files):
            raise ValueError("각 곡 폴더에 original.wav, A.wav, B.wav 세 파일을 직접 넣어 주세요.")
        songs.append(folder)
    if not songs:
        raise ValueError("실험 폴더에서 원곡과 두 후보가 들어 있는 하위 폴더를 찾지 못했습니다.")

    rng = Random(listener)
    rng.shuffle(songs)
    positions = [(1, 2), (2, 1)] * (len(songs) // 2)
    if len(songs) % 2:
        positions.append(rng.choice([(1, 2), (2, 1)]))
    rng.shuffle(positions)
    trials = [Trial(folder, "main", sides) for folder, sides in zip(songs, positions)]
    # Draw the repeated item from the first half and invert its visible sides.
    repeat = rng.choice(trials[:max(1, len(trials) // 2)])
    identity = rng.choice([1, 2])
    trials.insert(rng.randint(0, len(trials)), Trial(rng.choice(songs), "identity", (identity, identity)))
    trials.insert(rng.randint(min(len(trials), trials.index(repeat) + 2), len(trials)),
                  Trial(repeat.folder, "repeat", repeat.sides[::-1]))
    return trials


def _metadata(folder):
    manifest = folder / "manifest.json"
    if manifest.is_file():
        data = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or not isinstance(data.get("methods", {}), dict):
            raise ValueError("manifest.json의 설정과 methods는 JSON 객체여야 합니다.")
        return data
    comparison = folder / "comparison.json"
    if comparison.is_file():
        report = json.loads(comparison.read_text(encoding="utf-8-sig"))
        methods = {name: variant["description"] for name, variant in zip("AB", report["variants"])}
        request = report["request"]
        return {"methods": methods, "start": request["start"], "end": request["end"]}
    return {}


def prepare(trial):
    """Normalize in the same order for all listeners, including both controls."""
    tracks = [read_audio(trial.folder / name, 0, min_seconds=.4, max_seconds=30) for name in FILES]
    matched, levels = match_loudness(tracks)
    meta = _metadata(trial.folder)
    start = float(meta.get("start", 0))
    end = float(meta.get("end", matched[0].duration))
    if not 0 <= start < end <= matched[0].duration:
        raise ValueError("청취 시작과 끝이 음원 범위를 벗어났습니다.")
    variants = {}
    for side, index in zip("AB", trial.sides):
        source = "AB"[index - 1]
        variants[side] = dict(file=FILES[index], method=meta.get("methods", {}).get(source, source),
                              levels=levels[index])
    record = dict(song=trial.folder.name, kind=trial.kind, mapping=variants,
                  goal=str(meta.get("goal", DEFAULT_GOAL)), protect=str(meta.get("protect", "")),
                  start=start, end=end, original_levels=levels[0],
                  hashes={name: sha256(audio.pcm).hexdigest() for name, audio in zip(FILES, tracks)})
    record["automatic_tie"] = trial.kind != "identity" and np.array_equal(matched[1].pcm, matched[2].pcm)
    return [matched[0], *(matched[i] for i in trial.sides)], record


def save(path, record):
    """Publish a complete answer only once, even when two tabs submit together."""
    path.parent.mkdir(parents=True, exist_ok=True)
    answer = {**record, "saved_utc": datetime.now(timezone.utc).isoformat()}
    content = json.dumps(answer, ensure_ascii=False, allow_nan=False, indent=2)
    output = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(output.name)
    try:
        with output:
            output.write(content.encode("utf-8"))
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)
