"""Bounded decoding, crop selection and deterministic canonical PCM."""

import hashlib
import io
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from .schema import settings


def decode_audio(source, config=None, segment_start=None):
    config = settings(config)
    if isinstance(source, (str, Path)):
        path = Path(source)
        if path.stat().st_size > config["max_upload_bytes"]:
            raise ValueError("음원 파일이 업로드 크기 제한을 초과합니다.")
        content = path.read_bytes()
    elif isinstance(source, bytes):
        content = source
    elif hasattr(source, "getvalue"):
        content = source.getvalue()
    else:
        raise ValueError("파일 경로 또는 업로드 bytes가 필요합니다.")
    if len(content) > config["max_upload_bytes"]:
        raise ValueError("음원 파일이 업로드 크기 제한을 초과합니다.")
    try:
        with sf.SoundFile(io.BytesIO(content)) as audio:
            rate, frames = audio.samplerate, len(audio)
            duration = frames / rate
            if audio.channels > 8 or rate > 384000:
                raise ValueError("지원 범위를 벗어난 채널 수 또는 sample rate입니다.")
            if not config["min_duration_sec"] <= duration <= config["max_duration_sec"]:
                raise ValueError(f"음원 길이는 {config['min_duration_sec']}–{config['max_duration_sec']}초여야 합니다 (입력 {duration:.3f}초).")
            start = max(0.0, (duration - config["duration_sec"]) / 2) if segment_start is None else float(segment_start)
            if not np.isfinite(start) or start < 0 or start > max(0, duration - config["min_duration_sec"]):
                raise ValueError("선택 구간에 유효한 음원이 29초 이상 있어야 합니다.")
            audio.seek(round(start * rate))
            pcm = audio.read(round(config["duration_sec"] * rate), dtype="float32", always_2d=True).mean(axis=1)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise ValueError(f"음원을 디코딩할 수 없습니다: {exc}") from exc
    if not np.isfinite(pcm).all():
        raise ValueError("오디오 sample에 NaN/Inf가 있습니다.")
    waveform = librosa.resample(pcm, orig_sr=rate, target_sr=config["sample_rate"], res_type=config["res_type"])
    size = round(config["duration_sec"] * config["sample_rate"])
    valid = min(len(waveform), size)
    waveform = np.pad(waveform[:size], (0, max(0, size - len(waveform)))).astype(np.float32)
    qa = {"source_duration_sec": duration, "source_sample_rate": rate,
          "clip_duration_sec": valid / config["sample_rate"],
          "rms": float(np.sqrt(np.mean(waveform[:valid] ** 2))),
          "clipping_ratio": float(np.mean(np.abs(waveform[:valid]) >= 0.999)),
          "silence_ratio": float(np.mean(np.abs(waveform[:valid]) < 1e-5))}
    return waveform, valid, start, hashlib.sha256(content).hexdigest(), qa
