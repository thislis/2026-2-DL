"""Optional local ACE-Step 1.5 Cover client. No model imports in the GUI process."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import soxr

from .source import Audio


WORKER = Path(__file__).with_name("cover_worker.py").resolve()
TIMEOUT = 600
MODEL = "acestep-v15-turbo"
REQUIRED = (
    "acestep/handler.py", "acestep/inference.py",
    f"checkpoints/{MODEL}/model.safetensors", f"checkpoints/{MODEL}/silence_latent.pt",
    f"checkpoints/{MODEL}/config.json", f"checkpoints/{MODEL}/modeling_acestep_v15_turbo.py",
    "checkpoints/vae/config.json", "checkpoints/vae/diffusion_pytorch_model.safetensors",
    "checkpoints/Qwen3-Embedding-0.6B/config.json",
    "checkpoints/Qwen3-Embedding-0.6B/model.safetensors",
    "checkpoints/Qwen3-Embedding-0.6B/tokenizer.json",
)


def _paths():
    root = Path(os.getenv("FMA_ACE_STEP_ROOT", "runs/ACE-Step-1.5")).resolve()
    default = root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Keep POSIX venv symlinks intact so the worker can find its packages.
    python = Path(os.getenv("FMA_ACE_STEP_PYTHON", default)).absolute()
    return root, python


def available() -> bool:
    """Cheap local asset check, without loading the weights or probing the network."""
    root, python = _paths()
    return python.is_file() and all((root / name).is_file() for name in REQUIRED)


def _run(job, audio, reference, checkpoint):
    root, python = _paths()
    if not available():
        raise RuntimeError("ACE-Step 1.5 환경과 모델이 필요합니다. docs/genre-transfer/cover-setup.md를 확인하세요.")
    job["root"] = str(root)
    with tempfile.TemporaryDirectory(prefix="fma-cover-") as tmp:
        directory = Path(tmp)
        (directory / "source.wav").write_bytes(audio.wav())
        if reference is not None:
            (directory / "reference.wav").write_bytes(reference.wav())
        (directory / "job.json").write_text(json.dumps(job, allow_nan=False), encoding="utf-8")
        # Keep unrelated process secrets and hub credentials out of this worker.
        keep = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "USERPROFILE", "HOME",
                "LOCALAPPDATA", "APPDATA", "CUDA_VISIBLE_DEVICES", "CUDA_PATH", "LD_LIBRARY_PATH"}
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env.update(TEMP=tmp, TMPDIR=tmp, TMP=tmp, HF_HOME=str(directory / "hf"),
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", GRADIO_ANALYTICS_ENABLED="False",
                   ACESTEP_CHECKPOINTS_DIR=str(root / "checkpoints"))
        deadline = time.monotonic() + TIMEOUT
        with subprocess.Popen(
            [str(python), "-I", "-B", "-X", "utf8", str(WORKER)], cwd=tmp, env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            try:
                while process.poll() is None:
                    checkpoint("transferring", "ACE-Step이 선택한 구간을 다시 연주하는 중")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("ACE-Step 생성 시간 제한을 초과했습니다.")
                    try:
                        process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if process.poll() is None:
                    # Windows venv launchers can wrap a second Python process.
                    # Let the interpreter exit too, before removing its WAV files.
                    (directory / "cancel").touch()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        checkpoint("transferring", "ACE-Step 결과 확인 중")
        status = directory / "status.json"
        if not status.exists():
            raise RuntimeError("ACE-Step 워커가 종료됐습니다. 전용 환경과 장치 메모리를 확인하세요.")
        info = json.loads(status.read_text(encoding="utf-8"))
        if process.returncode or "error" in info:
            raise RuntimeError(f"ACE-Step 생성 실패 · {info.get('error', '출력 확인 필요')}")
        return np.load(directory / "result.npy", allow_pickle=False), info


def _rms(pcm):
    return float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))


def generate(audio: Audio, *, prompt: str, strength: float, seed: int,
             bpm: float | None, key: str, checkpoint, reference: Audio | None = None,
             instrumental: bool = False) -> tuple[Audio, dict]:
    """Request a single cover, restoring frame count, channel layout and source RMS."""
    checkpoint("transferring", "ACE-Step 입력 확인 중")
    if not 0 <= strength <= 1:
        raise ValueError("전환 강도는 0과 1 사이여야 합니다.")
    if strength == 0:
        return audio, {"model": MODEL, "bypass": True}
    if not prompt.strip() or not 10 <= audio.duration <= 30 or _rms(audio.pcm) < 1e-6:
        raise ValueError("ACE-Step에는 스타일 설명과 소리가 있는 10~30초 원곡이 필요합니다.")
    if reference is not None and (not 2 <= reference.duration <= 30 or _rms(reference.pcm) < 1e-6):
        raise ValueError("ACE-Step 참조곡에서 소리가 있는 2~30초를 선택하세요.")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("ACE-Step 시드는 0 이상 2³² 미만의 정수여야 합니다.")
    device = os.getenv("FMA_ACE_STEP_DEVICE", "auto").lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("FMA_ACE_STEP_DEVICE는 auto, cpu, cuda 중에서 선택하세요.")
    # The model's control describes adherence to the source, the GUI's control
    # describes desired change. Keep some source conditioning even at 100%.
    params = dict(model=MODEL, device=device, seed=int(seed), steps=8,
                  instrumental=bool(instrumental), reference=reference is not None,
                  audio_cover_strength=1 - .8 * float(strength),
                  bpm=round(bpm) if bpm is not None and 30 <= bpm <= 300 else None,
                  keyscale=key or "")
    pcm, metadata = _run(dict(params, prompt=prompt.strip()), audio, reference, checkpoint)
    rate = metadata["sample_rate"]
    if (pcm.ndim != 2 or pcm.shape[1] not in (1, 2) or not np.isfinite(pcm).all()
            or rate != 48000 or abs(len(pcm) / rate - audio.duration) > .25):
        raise ValueError("생성된 오디오의 길이·채널·샘플 값이 허용 범위를 벗어났습니다.")
    if pcm.shape[1] != audio.pcm.shape[1]:
        pcm = (pcm.mean(axis=1, keepdims=True) if audio.pcm.shape[1] == 1
               else np.repeat(pcm, 2, axis=1))
    if rate != audio.rate:
        pcm = soxr.resample(pcm, rate, audio.rate)
    difference = len(audio.pcm) - len(pcm)
    pcm = pcm[:len(audio.pcm)].copy()
    if abs(difference) > 1:
        fade = min(len(pcm), round(.01 * audio.rate))
        if fade:
            pcm[-fade:] *= np.linspace(1, 0, fade)[:, None]
    if difference > 0:
        pcm = np.pad(pcm, ((0, difference), (0, 0)))
    if _rms(pcm) < 1e-6:
        raise ValueError("ACE-Step 결과가 무음이거나 너무 작아 비교할 수 없습니다.")
    ratio = _rms(audio.pcm) / _rms(pcm)
    result = audio.with_pcm(pcm * ratio)
    metadata.update(params, tail_adjustment_frames=difference, gain_db=20 * math.log10(ratio),
                    prompt_sha256=sha256(prompt.strip().encode()).hexdigest())
    return result, metadata
