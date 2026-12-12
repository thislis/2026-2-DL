"""Run optional, local-only model jobs outside the main PyTorch environment."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import soxr

from . import model_worker
from .model_worker import MODELS, RATE, STEMS, model_path
from .render import Effect
from .source import Audio


PYTHON = Path("runs/editing-env") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
ENTRY = Path(model_worker.__file__).resolve()
TIMEOUT = 600


def available() -> dict[str, bool]:
    return {name: PYTHON.is_file() and model_path(name).is_file() for name in MODELS}


def version(backend: str) -> str:
    package = "demucs-4.0.1" if backend == "htdemucs" else "stemfx-0.2.0"
    worker_hash = sha256(ENTRY.read_bytes() + Path(__file__).read_bytes()).hexdigest()
    return f"{backend}:{package}:{MODELS[backend][1]}:{worker_hash}"


def _run(name, device, arrays, checkpoint):
    if device not in ("cpu", "cuda"):
        raise ValueError("처리 장치는 cpu 또는 cuda를 선택하세요.")
    if not available()[name]:
        raise RuntimeError(f"{name} 모델 설치가 필요합니다. docs/audio-editing/model-setup.md를 확인하세요.")
    state = "transferring" if name == "stemfx" else "separating"
    message = "참조곡의 효과 설정을 찾는 중" if name == "stemfx" else f"{name} 악기 분리 중"
    checkpoint(state, message)
    with tempfile.TemporaryDirectory(prefix="fma-edit-") as directory:
        folder = Path(directory)
        np.savez(folder / "input.npz", **arrays)
        command = [str(PYTHON.resolve()), "-I", "-X", "utf8", str(ENTRY), name,
                   "--job", directory, "--device", device]
        deadline = time.monotonic() + TIMEOUT
        with subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as process:
            try:
                while True:
                    checkpoint(state, message)
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{name} 처리 시간이 제한을 초과했습니다.")
                    try:
                        _, errors = process.communicate(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    process.kill()
                    # Windows venv launchers can exit before the interpreter
                    # releases its inherited handles and the job's audio files.
                    process.communicate()
        checkpoint(state, message)
        if process.returncode:
            lines = errors.decode("utf-8", errors="replace").strip().splitlines()
            reason = lines[-1][:300] if lines else f"종료 코드 {process.returncode}"
            raise RuntimeError(f"{name} 처리 실패 · {reason}")
        if name == "stemfx":
            return json.loads((folder / "chain.json").read_text(encoding="utf-8"))
        with np.load(folder / "stems.npz", allow_pickle=False) as result:
            return {key: result[key] for key in STEMS}


def _stereo(pcm, rate):
    """Convert only model inputs to 44.1 kHz stereo, preserving channel gain."""
    if pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or not np.isfinite(pcm).all():
        raise ValueError("분리 입력은 유효한 모노 또는 스테레오 음원이어야 합니다.")
    if rate != RATE:
        pcm = soxr.resample(pcm, rate, RATE)
    if pcm.shape[1] == 1:
        pcm = np.repeat(pcm, 2, axis=1)
    return np.ascontiguousarray(pcm.T, dtype=np.float32)


def separate(audio: Audio, backend: str, device: str, checkpoint) -> dict[str, np.ndarray]:
    if backend not in ("htdemucs", "scnet"):
        raise ValueError("지원하지 않는 분리 모델입니다.")
    mix = _stereo(audio.pcm, audio.rate)
    if mix.mean(axis=0).std() < 1e-6:
        raise ValueError("모노 합산 신호가 너무 작아 악기를 분리하기 어렵습니다.")
    parts = _run(backend, device, {"mix": mix}, checkpoint)
    aligned = {}
    for name, part in parts.items():
        if part.shape != mix.shape or not np.isfinite(part).all():
            raise ValueError(f"{name} 분리 결과가 올바르지 않습니다.")
        pcm = part.T
        if audio.pcm.shape[1] == 1:
            pcm = pcm.mean(axis=1, keepdims=True)
        if audio.rate != RATE:
            pcm = soxr.resample(pcm, RATE, audio.rate)
        # Rounding twice can add or drop a frame. Time zero remains aligned.
        frames = len(audio.pcm)
        if len(pcm) < frames:
            pcm = np.pad(pcm, ((0, frames - len(pcm)), (0, 0)))
        aligned[name] = np.ascontiguousarray(pcm[:frames], dtype=np.float32)
    return aligned


def _excerpt(stems, rate, target):
    if target not in STEMS or set(stems) != set(STEMS):
        raise ValueError("StemFX에 보컬·베이스·드럼·기타 반주 네 파트가 필요합니다.")
    source = stems[target]
    if any(part.shape != source.shape for part in stems.values()) or len(source) < rate * 10:
        raise ValueError("네 스템의 크기가 같고 길이가 10초 이상이어야 합니다.")
    # Choose one common 10-second region, never a different one per part.
    seconds = len(source) // rate
    power = np.square(source[:seconds * rate], dtype=np.float64)
    energy = power.reshape(seconds, -1).mean(axis=1)
    windows = np.convolve(energy, np.ones(10) / 10, mode="valid")
    start = int(windows.argmax()) * rate
    if windows.max() < 1e-10:
        raise ValueError("StemFX가 비교할 악기 소리가 너무 작습니다.")
    return {key: _stereo(part[start:start + rate * 10], rate) for key, part in stems.items()}


# MultiAFx names and units after the StemFX tokenizer's denormalization.
_BELLS = {"am_peaking_filter": ("center_freq", "q"),
          "ta_equalizer_biquad": ("center_freq", "Q"),
          "sox_equalizer": ("frequency", "width_q")}


def _first_effect(chain, rate):
    """Use the first supported step in chain order, never execute model payloads."""
    for step in chain:
        name = step.get("effect")
        params = step.get("params") or {}
        gain = params.get("gain_db")
        if not isinstance(gain, (float, int)) or not np.isfinite(gain) or abs(gain) < 1e-4:
            continue
        gain = float(np.clip(gain, -3.0, 3.0))
        if name in ("am_gain", "sox_gain", "ta_gain"):
            return Effect("gain", gain)
        if name in _BELLS:
            freq_key, width_key = _BELLS[name]
            kind, minimum, maximum = "bell", 0.5, 5.0
        elif name == "am_high_shelf_filter":
            freq_key, width_key = "center_freq", "q"
            kind, minimum, maximum = "shelf", 0.1, 0.999
        elif name == "sox_treble":
            freq_key, width_key = "frequency", "slope"
            kind, minimum, maximum = "shelf", 0.3, 0.7
        else:
            continue
        frequency, width = params.get(freq_key), params.get(width_key)
        if not all(isinstance(value, (int, float)) for value in (frequency, width)):
            continue
        if not (50 <= frequency <= 12000 and frequency < rate / 2 and minimum <= width <= maximum):
            continue
        if name == "am_high_shelf_filter":
            # Equate RBJ alpha(Q) and alpha(S) at the clipped gain. A slope
            # above 1 would overshoot, so keep the steepest monotonic shelf.
            amplitude = 10 ** (gain / 40)
            width = min(1.0, 1 / (1 + (1 / width ** 2 - 2) / (amplitude + 1 / amplitude)))
        return Effect(kind, gain, float(frequency), float(width))
    return None


def style(stems, rate, reference_stems, reference_rate, target, device, checkpoint) -> Effect | None:
    inputs = _excerpt(stems, rate, target)
    reference = _excerpt(reference_stems, reference_rate, target)
    inputs.update({"ref_" + name: part for name, part in reference.items()})
    chains = _run("stemfx", device, inputs, checkpoint)
    return _first_effect(chains.get(target, []), rate)
