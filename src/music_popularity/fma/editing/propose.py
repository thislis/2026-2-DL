"""Find sustained differences in the native mix and suggest bounded EQ trials."""

from dataclasses import dataclass
from itertools import groupby

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.signal import find_peaks

from ..preprocessing.schema import DEFAULTS
from .render import Effect
from .source import Audio


# Nominal third-octave boundaries, including the two measured bands exactly.
_EDGES = np.array([80, 100, 125, 160, 200, 252, 317.5, 400, 500, 630, 800, 1000,
                   1250, 1600, 2000, 2500, 3150, 4000, 5040, 6350, 8000])
_CENTERS = np.sqrt(_EDGES[:-1] * _EDGES[1:]).round()
_BANDS = {"low_mid": (200, 400), "high": (4000, 8000)}
_MIN_BAND_DB = -55.0
_MIN_DIFFERENCE_DB = 2.0


@dataclass(frozen=True)
class Observation:
    start: float
    end: float
    band: str
    measured_db: float
    baseline_db: float | None
    frequency: float
    basis: str

    @property
    def description(self) -> str:
        low, high = _BANDS[self.band]
        label = f"{low:,}–{high:,} Hz 대역의 에너지 비중"
        if self.baseline_db is None:
            return f"{label}은 80 Hz–8 kHz 전체 대비 {self.measured_db:.1f} dB입니다."
        difference = self.measured_db - self.baseline_db
        if abs(difference) < 0.05:
            return f"{label}이 {self.basis}과 비슷합니다."
        direction = "높습니다" if difference > 0 else "낮습니다"
        return f"{label}이 {self.basis}보다 {abs(difference):.1f} dB {direction}."


@dataclass(frozen=True)
class _Section:
    start: float
    end: float
    db: float
    onset_density: float
    fractions: np.ndarray

    def relative_db(self, band: str) -> float:
        low, high = _BANDS[band]
        share = self.fractions[(_CENTERS >= low) & (_CENTERS < high)].sum()
        return float(10 * np.log10(max(share, 1e-12)))


def _measure(audio: Audio, start: float, end: float) -> _Section | None:
    """Sum power across channels before taking ratios, preserving out-of-phase sounds."""
    if not 0 <= start < end <= audio.duration:
        raise ValueError("측정 구간이 유효한 음원의 범위를 벗어났습니다.")
    if audio.rate < 2 * _EDGES[-1]:
        return None
    pcm = audio.pcm[round(start * audio.rate):round(end * audio.rate)]
    size = round(0.1 * audio.rate)
    if len(pcm) < size:
        return None
    frames = np.lib.stride_tricks.sliding_window_view(pcm, size, axis=0)[::size // 2]
    taper = np.hanning(size).astype(np.float32)
    bins = np.searchsorted(rfftfreq(size, 1 / audio.rate), _EDGES)
    energy = np.empty((len(frames), len(_CENTERS)))
    # Batches keep high-rate stereo files from allocating a full-clip complex STFT.
    for first in range(0, len(frames), 32):
        magnitude = np.abs(rfft(frames[first:first + 32] * taper, axis=-1))
        power = np.square(magnitude, dtype=np.float64).sum(axis=1)
        energy[first:first + 32] = np.add.reduceat(power[:, :bins[-1]], bins[:-1], axis=1)
    energy *= 2 / (size * np.dot(taper, taper) * pcm.shape[1])
    total = energy.sum(axis=1)
    active = total > max(1e-7, total.max() * 1e-4)
    if not active.any():
        return None
    mean = energy[active].mean(axis=0)
    # Count peaks of positive spectral flux on the same time grid as the bands.
    flux = np.maximum(0, np.diff(np.sqrt(energy), axis=0)).sum(axis=1)
    peaks, _ = find_peaks(flux, distance=2, prominence=0.1 * np.sqrt(mean.sum()))
    return _Section(start, end, float(10 * np.log10(mean.sum())),
                    len(peaks) / (end - start), mean / mean.sum())


def band_db(audio: Audio, start: float, end: float, band: str) -> float | None:
    """Energy of a measured band in dB relative to the 80 Hz–8 kHz power."""
    section = _measure(audio, start, end)
    if section is None:
        return None
    value = section.relative_db(band)
    return value if value >= _MIN_BAND_DB else None


def _windows(audio: Audio) -> list[_Section]:
    sections = []
    for second in range(int(audio.duration) - 1):
        section = _measure(audio, second, second + 2)
        if section is not None:
            sections.append(section)
    return sections


def _independent(sections):
    selected = []
    for section in sections:
        if not selected or selected[-1].end <= section.start:
            selected.append(section)
    return selected


def _baseline(segment, windows, reference):
    if len(reference) >= 3:
        return reference, "참조곡의 활성 구간 중앙값"
    outside = [w for w in windows if w.end <= segment.start or w.start >= segment.end]
    peers = _independent(w for w in outside if abs(w.db - segment.db) <= 4
                         and abs(w.onset_density - segment.onset_density) <= 1)
    if len(peers) >= 3:
        return peers, "음량·소리 시작 빈도가 비슷한 구간 중앙값"
    others = _independent(outside)
    if len(others) >= 3:
        return others, "같은 곡의 다른 활성 구간 중앙값"
    return [], "선택 구간"


def _profile(section):
    return 10 * np.log10(np.maximum(section.fractions, 1e-12))


def _observation(segment, band, windows, reference):
    measured = segment.relative_db(band)
    if measured < _MIN_BAND_DB:
        return None
    peers, basis = _baseline(segment, windows, reference)
    baseline = None
    low, high = _BANDS[band]
    active = (_CENTERS >= low) & (_CENTERS < high)
    levels = _profile(segment)
    scores = levels
    if peers:
        median_db = float(np.median([peer.relative_db(band) for peer in peers]))
        if median_db >= _MIN_BAND_DB:
            baseline = median_db
            # A nearly empty bin can show huge dB jumps from leakage alone.
            typical = np.median([_profile(peer) for peer in peers], axis=0)
            comparable = active & (levels >= _MIN_BAND_DB) & (typical >= _MIN_BAND_DB)
            if comparable.any():
                active = comparable
                scores = (levels - typical) * np.sign(measured - baseline)
    frequency = float(_CENTERS[np.argmax(np.where(active, scores, -np.inf))])
    return Observation(segment.start, segment.end, band, measured, baseline, frequency, basis)


def manual_observation(audio: Audio, start: float, end: float, band: str,
                       reference: Audio | None = None) -> Observation | None:
    """A listener-selected interval may be edited even without comparison windows."""
    segment = _measure(audio, start, end)
    if segment is None:
        return None
    peers = _independent(_windows(reference)) if reference is not None else []
    windows = [] if len(peers) >= 3 or end - start > audio.duration - 6 else _windows(audio)
    return _observation(segment, band, windows, peers)


def _direction(observation):
    if observation is None or observation.baseline_db is None:
        return 0
    delta = observation.measured_db - observation.baseline_db
    if abs(delta) < _MIN_DIFFERENCE_DB:
        return 0
    return 1 if delta > 0 else -1


def _rank(observations, explanations):
    """XAI can reorder measured candidates but never supplies the EQ direction."""
    methods = (explanations or {}).get("methods", {})
    shap = methods.get("group-shap", {})
    prefer_high = False
    if shap.get("status") == "completed" and shap.get("converged"):
        names = shap.get("group_names", [])
        values = np.abs(np.asarray(shap.get("values", [])).reshape(-1))
        if len(names) == len(values) and np.isfinite(values).all():
            spectral = {"spectral_centroid", "spectral_rolloff"}
            share = sum(val for key, val in zip(names, values) if key in spectral)
            prefer_high = share > max(1e-4, 0.1 * values.sum())

    cam = methods.get("gradcam", {})
    activation = np.asarray(cam.get("values", []))
    highlight = None
    if (cam.get("status") == "completed" and not cam.get("all_zero") and
            activation.ndim == 2 and activation.size and np.isfinite(activation).all()):
        strength = np.maximum(activation, 0).sum(axis=0)
        if np.ptp(strength) > 0:
            highlight = np.argmax(strength) * DEFAULTS["hop_length"] / DEFAULTS["sample_rate"]

    def priority(item):
        overlaps = highlight is not None and item.start <= highlight < item.end
        return (prefer_high and item.band == "high", overlaps, item.end - item.start,
                abs(item.measured_db - item.baseline_db))

    return sorted(observations, key=priority, reverse=True)


def observe(audio: Audio, explanations=None, reference: Audio | None = None) -> list[Observation]:
    """Up to two non-overlapping runs of three or more same-direction 2 s windows."""
    windows = _windows(audio)
    peers = _independent(_windows(reference)) if reference is not None else []
    candidates = []
    for band in _BANDS:
        by_start = {w.start: _observation(w, band, windows, peers) for w in windows}
        # Missing (silent) windows break a run, even if both sides have the same sign.
        series = (by_start.get(s) for s in range(int(audio.duration) - 1))
        for direction, group in groupby(series, key=_direction):
            run = list(group)
            if not direction or len(run) < 3:
                continue
            segment = _measure(audio, run[0].start, run[-1].end)
            if segment is not None:
                result = _observation(segment, band, windows, peers)
                if _direction(result) == direction:
                    candidates.append(result)

    picked = []
    for item in _rank(candidates, explanations):
        if all(item.end <= other.start or item.start >= other.end for other in picked):
            picked.append(item)
        if len(picked) == 2:
            break
    return picked


def _adaptive_db(difference: float) -> float:
    return float(np.clip(round(abs(difference)) / 2, 0.5, 3.0))


def effects(observation: Observation, direction: int = 0,
            strength: float | None = None) -> list[Effect]:
    if direction not in (-1, 0, 1):
        raise ValueError("편집 방향은 감소, 양쪽 또는 증가 중에서 선택하세요.")
    if strength is None:
        strength = 1.5
        if direction and observation.baseline_db is not None:
            strength = _adaptive_db(observation.measured_db - observation.baseline_db)
    if not 0 < strength <= 3:
        raise ValueError("편집 강도는 0 dB 초과, 3 dB 이하여야 합니다.")
    kind = "bell" if observation.band == "low_mid" else "shelf"
    signs = [direction] if direction else [-1, 1]
    return [Effect(kind, sign * strength, observation.frequency) for sign in signs]


def _reference_gap(audio, reference, start, end, *, shared_only):
    segment = _measure(audio, start, end)
    target = _measure(reference, 0, reference.duration)
    if segment is None or target is None:
        return None
    levels, goal = _profile(segment), _profile(target)
    common = (levels >= _MIN_BAND_DB) & (goal >= _MIN_BAND_DB)
    if not common.any():
        return None
    if shared_only:
        return np.where(common, goal - levels, np.nan)
    # Keep the distance denominator fixed when EQ pushes a band below the floor.
    return np.maximum(goal, _MIN_BAND_DB) - np.maximum(levels, _MIN_BAND_DB)


def reference_distance(audio: Audio, reference: Audio, start: float, end: float) -> float | None:
    """Mean absolute difference across all 20 bands, floored at −55 dB."""
    gap = _reference_gap(audio, reference, start, end, shared_only=False)
    return None if gap is None else float(np.mean(np.abs(gap)))


def reference_effect(audio: Audio, reference: Audio, start: float, end: float) -> Effect | None:
    gap = _reference_gap(audio, reference, start, end, shared_only=True)
    if gap is None or np.nanmax(np.abs(gap)) < 0.5:
        return None
    index = int(np.nanargmax(np.abs(gap)))
    gain = _adaptive_db(gap[index]) * float(np.sign(gap[index]))
    high = _CENTERS[index] >= 4000 and np.all(gap[index:] * gain > 0)
    return Effect("shelf" if high else "bell", gain, float(_CENTERS[index]))
