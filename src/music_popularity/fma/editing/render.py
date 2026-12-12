"""Native-rate EQ and time-local, residual-preserving stem edits."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.signal import sosfilt

from .source import Audio


@dataclass(frozen=True)
class Effect:
    kind: str
    gain_db: float
    frequency: float = 0.0
    q: float = 1.0

    def __post_init__(self):
        if self.kind not in ("gain", "bell", "shelf"):
            raise ValueError("지원하지 않는 편집 효과입니다.")
        if not np.isfinite([self.gain_db, self.frequency, self.q]).all() or self.q <= 0:
            raise ValueError("효과의 게인·주파수·폭을 확인하세요.")
        if self.kind == "shelf" and self.q > 1:
            raise ValueError("하이 셸프 기울기 S는 0보다 크고 1 이하여야 합니다.")


def _biquad(effect: Effect, rate: int) -> np.ndarray:
    """RBJ Audio EQ Cookbook, with Q for a peaking EQ and S for a high shelf."""
    if not 0 < effect.frequency < rate / 2:
        raise ValueError("EQ 주파수는 0보다 크고 샘플레이트의 절반보다 낮아야 합니다.")
    amplitude = 10 ** (effect.gain_db / 40)
    angle = 2 * math.pi * effect.frequency / rate
    cosine = math.cos(angle)
    sine = math.sin(angle)
    if effect.kind == "bell":
        alpha = sine / (2 * effect.q)
        b = [1 + alpha * amplitude, -2 * cosine, 1 - alpha * amplitude]
        a = [1 + alpha / amplitude, -2 * cosine, 1 - alpha / amplitude]
    else:
        slope = effect.q
        alpha = 0.5 * sine * math.sqrt((amplitude + 1 / amplitude) * (1 / slope - 1) + 2)
        beta = 2 * math.sqrt(amplitude) * alpha
        plus, minus = amplitude + 1, amplitude - 1
        b = [amplitude * (plus + minus * cosine + beta),
             -2 * amplitude * (minus + plus * cosine),
             amplitude * (plus + minus * cosine - beta)]
        a = [plus - minus * cosine + beta, 2 * (minus - plus * cosine),
             plus - minus * cosine - beta]
    return np.array([b + a]) / a[0]


def blend(audio: Audio, delta: np.ndarray, start: float, end: float) -> Audio:
    """Add the edited-minus-dry signal with 30 ms cosine ramps inside the region."""
    if not 0 <= start < end <= audio.duration:
        raise ValueError("편집 구간이 유효 음원 범위를 벗어났습니다.")
    if delta.shape != audio.pcm.shape:
        raise ValueError("변경분과 원본의 길이 또는 채널 수가 다릅니다.")
    first, stop = round(start * audio.rate), round(end * audio.rate)
    count = stop - first
    if count < 3:
        raise ValueError("편집 구간이 너무 짧습니다.")
    fade = min(round(audio.rate * 0.030), count // 2)
    change = delta[first:stop].astype(np.float32, copy=True)
    if fade:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade))
        change[:fade] *= ramp[:, None]
        change[-fade:] *= ramp[::-1, None]
    edited = audio.pcm.copy()
    edited[first:stop] += change
    return audio.with_pcm(edited)


def apply_effect(audio: Audio, effect: Effect, start: float, end: float,
                 stem: np.ndarray | None = None) -> Audio:
    """Use clip-relative seconds, applying the effect to one source or the mix."""
    dry = audio.pcm if stem is None else np.asarray(stem, dtype=np.float32)
    if dry.shape != audio.pcm.shape or not np.isfinite(dry).all():
        raise ValueError("스템의 길이·채널 수·샘플 값을 확인하세요.")
    if effect.kind == "gain":
        delta = dry * (10 ** (effect.gain_db / 20) - 1)
    else:
        # Filter from the start of the clip to warm up the state before the edit.
        wet = sosfilt(_biquad(effect, audio.rate), dry, axis=0)
        delta = wet - dry
    return blend(audio, delta, start, end)
