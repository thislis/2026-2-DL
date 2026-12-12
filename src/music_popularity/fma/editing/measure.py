"""Fixed-gain EBU R128 matching for same-clip comparisons."""

import math

import numpy as np
import pyebur128 as ebu

from .source import Audio


PEAK_LIMIT_DBTP = -1.0
LOUDNESS_TOLERANCE_LU = 0.2


def measure_loudness(audio: Audio) -> tuple[float, float]:
    """Return integrated LUFS and maximum true peak across channels in dBTP."""
    if audio.duration < 0.4 or audio.rate < 8000:
        raise ValueError("음량 측정에는 0.4초 이상, 8 kHz 이상의 음원이 필요합니다.")
    channels = audio.pcm.shape[1]
    mode = ebu.MeasurementMode.MODE_I | ebu.MeasurementMode.MODE_TRUE_PEAK
    meter = ebu.R128State(channels, audio.rate, mode)
    meter.add_frames(audio.pcm.ravel(), len(audio.pcm))
    loudness = ebu.get_loudness_global(meter)
    # Flush the oversampling filter after reading LUFS so a peak at EOF counts.
    meter.add_frames(np.zeros(32 * channels, dtype=np.float32), 32)
    peak = max(ebu.get_true_peak(meter, channel) for channel in range(channels))
    if not math.isfinite(loudness) or not math.isfinite(peak) or peak <= 0:
        raise ValueError("무음이거나 너무 작아 음량을 비교할 수 없습니다.")
    return loudness, 20 * math.log10(peak)


def match_loudness(tracks: list[Audio]) -> tuple[list[Audio], list[dict]]:
    """Match every variant to a single target without compression or limiting."""
    if not tracks:
        raise ValueError("비교할 음원이 없습니다.")
    original = tracks[0]
    for track in tracks[1:]:
        if (track.rate != original.rate or track.start_frame != original.start_frame
                or track.pcm.shape != original.pcm.shape):
            raise ValueError("비교 음원의 시작·길이·채널·샘플레이트가 일치해야 합니다.")

    readings = [measure_loudness(track) for track in tracks]
    # A small margin keeps float32 rounding from crossing the hard true peak cap.
    ceiling = min(level - peak + PEAK_LIMIT_DBTP for level, peak in readings) - 1e-4
    target = min(readings[0][0], ceiling)
    matched, metrics = [], []
    for track, (level, peak) in zip(tracks, readings):
        gain_db = target - level
        for attempt in range(2):
            adjusted = track.with_pcm(track.pcm * (10 ** (gain_db / 20)))
            lufs, peak_dbtp = measure_loudness(adjusted)
            if abs(target - lufs) <= LOUDNESS_TOLERANCE_LU / 2 and peak_dbtp <= PEAK_LIMIT_DBTP:
                break
            # Absolute gating can change the measured level after gain adjustment.
            gain_db += min(target - lufs, PEAK_LIMIT_DBTP - peak_dbtp - 1e-4)
        else:
            raise ValueError("보정 후 음량 차이 또는 트루피크가 비교 허용 범위를 벗어났습니다.")
        matched.append(adjusted)
        metrics.append(dict(input_lufs=level, input_peak_dbtp=peak, gain_db=gain_db,
                            lufs=lufs, peak_dbtp=peak_dbtp))
    return matched, metrics
