"""Local, descriptive music measurements on an unpadded excerpt.

All times refer to the start of the excerpt. Beat grids assume a steady pulse and
four beats per bar. A prominent spectral peak is only a proxy for the lead part.
"""

import numpy as np
from scipy.fft import rfft, rfftfreq
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import correlate, find_peaks
import soxr

from .source import Audio

_RATE = 16000
_HOP = _RATE // 100
_NOTES = "C C# D D# E F F# G G# A A# B".split()
_EDGES = np.array([40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
                   1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000])
_UNKNOWN = "미확인"


def _spectra(pcm, size, hop):
    """Sum stereo power, including opposite-polarity content. Bound FFT memory."""
    data = np.pad(pcm, ((size // 2, size // 2), (0, 0)))
    frames = np.lib.stride_tricks.sliding_window_view(data, size, axis=0)[:-1:hop]
    window = np.hanning(size).astype(np.float32)
    for first in range(0, len(frames), 128):
        fft = rfft(frames[first:first + 128] * window, n=size * 2)
        yield np.sum(np.abs(fft) ** 2, axis=1, dtype=np.float64)


def _spectrum(pcm, nyquist):
    size = 768
    freqs = rfftfreq(2 * size, 1 / _RATE)
    indices = np.searchsorted(freqs, _EDGES)
    bands = []
    energy = np.zeros(len(freqs))
    for power in _spectra(pcm, size, _HOP):
        power[:, freqs >= nyquist] = 0
        energy += power.sum(axis=0)
        bands.append(np.add.reduceat(power[:, :indices[-1]], indices[:-1], axis=1))
    bands = np.concatenate(bands)
    profile = bands.sum(axis=0)
    overall = profile.sum()
    result = dict(centroid_hz=None, bass_ratio=None, high_ratio=None, dynamic_range_db=None,
                  crest_db=None, spectrum=None, nyquist=int(nyquist))
    if overall <= 1e-12:
        return result, np.zeros(len(bands))
    profile /= overall
    level = bands.sum(axis=1)
    active_db = 10 * np.log10(level[level > level.max() * 1e-6])
    result.update(
        centroid_hz=round(float(energy[indices[0]:] @ freqs[indices[0]:] / overall), 2),
        bass_ratio=float(profile[_EDGES[:-1] < 250].sum()),
        high_ratio=float(profile[_EDGES[:-1] >= 4000].sum()) if nyquist > 4000 else None,
        dynamic_range_db=round(float(np.ptp(np.percentile(active_db, [5, 95]))), 2),
        crest_db=round(float(20 * np.log10(np.abs(pcm).max() / np.sqrt(np.mean(pcm ** 2)))), 2),
        spectrum=profile.tolist(),
    )
    # Positive spectral flux, removing slow energy changes and ignoring tiny peaks.
    diff = np.diff(np.sqrt(bands), axis=0, prepend=0)
    onset = np.maximum(diff, 0).sum(axis=1)
    # Padding a sustained chord at either crop boundary can dominate real hits.
    onset[:3] = onset[-3:] = 0
    onset = np.maximum(onset - uniform_filter1d(onset, 41), 0)
    onset[onset < .04 * onset.max()] = 0
    return result, onset


def _pulse(onset, duration):
    missing = dict(bpm=None, beats=[], beat_confidence=0., downbeat=0., downbeat_reliable=False)
    if duration < 2 or onset.max() <= 0:
        return missing
    peaks = find_peaks(np.pad(onset, 1), distance=7, height=.075 * onset.max())[0] - 1
    if len(peaks) < 4:
        return missing
    smooth = gaussian_filter1d(onset, 1.6)
    ac = correlate(smooth, smooth, mode="full", method="fft")[len(smooth) - 1:]
    ac /= ac[0]
    # Prefer tempos with repeated evidence across multiple beat intervals.
    lags = np.arange(6000 / 190, 100.01, .05)
    score = sum(weight * np.interp(lags * k, np.arange(len(ac)), ac, right=0)
                for k, weight in enumerate([.46, .29, .15, .10], 1))
    prior = np.exp(-.5 * (np.log2(6000 / lags / 115) / .75) ** 2)
    best = np.argmax(score * prior)
    # A strong subdivision can be the actual pulse. Fit the faster hypothesis
    # when there is as much periodic evidence there as on the half-time grid.
    double = np.argmin(abs(lags - lags[best] / 2))
    if lags[best] >= 2 * lags[0] - .25 and score[double] >= .95 * score[best]:
        best = double
    if score[best] < .12 or score[best] - np.median(score) < .08:
        return missing
    lag = lags[best]
    # Spectral flux peaks shortly before a transient in a centered Hann window.
    events = peaks + (peaks > 0)
    phases = np.arange(0, lag)
    offsets = (events[:, None] - phases + lag / 2) % lag - lag / 2
    phase = phases[(onset[peaks] @ np.exp(-.5 * (offsets / 3) ** 2)).argmax()]
    beat_numbers = np.round((events - phase) / lag)
    close = np.abs(events - phase - lag * beat_numbers) <= 5
    if np.unique(beat_numbers[close]).size >= 4:
        fitted, offset = np.polyfit(beat_numbers[close], events[close], 1, w=onset[peaks[close]])
        if abs(fitted - lag) < 2 and 6000 / 190 <= fitted <= 100.05:
            lag, phase = fitted, offset % fitted
    if phase > lag - 1.5:
        phase = 0.
    beats = np.arange(phase, duration * 100, lag)
    if len(beats) < 4:
        return missing
    hits = np.abs(beats[:, None] - events) <= 5
    coverage = hits.any(axis=1).mean()
    if coverage < .35:
        return missing
    accents = np.max(hits * onset[peaks], axis=1)
    bar = np.array([accents[i::4].mean() for i in range(4)])
    strongest = bar.argmax()
    reliable = (len(beats) >= 12 and coverage > .6 and score[best] >= .25
                and bar[strongest] > 1.2 * np.partition(bar, -2)[-2])
    return dict(bpm=round(float(6000 / lag), 2), beats=(beats / 100).round(4).tolist(),
                beat_confidence=round(float(score[best] * coverage), 3),
                downbeat=round(float(beats[strongest] / 100), 4), downbeat_reliable=bool(reliable))


def _templates(minor):
    third = 3 if minor else 4
    values = np.zeros(12)
    values[[0, third, 7]] = 1
    triads = [np.roll(values, i) for i in range(12)]
    values[[2, 5, 8 if minor else 9, 10 if minor else 11]] = .5
    values[[0, third, 7]] = [2.6, 1.8, 2.]
    return triads, [np.roll(values, i) for i in range(12)]


_MAJOR, _MINOR = _templates(False), _templates(True)
_TRIADS = np.array(_MAJOR[0] + _MINOR[0])
_KEYS = np.array(_MAJOR[1] + _MINOR[1])


def _harmony(profile, *, key=False):
    if not profile.any() or np.sum(profile > .09 * profile.max()) < 3:
        return _UNKNOWN if key else "N"
    unit = profile / np.linalg.norm(profile)
    if key:
        scores = _KEYS @ unit / np.linalg.norm(_KEYS[0])
    else:
        scores = _TRIADS @ unit / np.sqrt(3)
    winner = int(scores.argmax())
    if scores[winner] < .7 or scores[winner] - np.partition(scores, -2)[-2] < .025:
        return _UNKNOWN if key else "N"
    if key:
        return _NOTES[winner % 12] + (" Major" if winner < 12 else " Minor")
    return _NOTES[winner % 12] + ("" if winner < 12 else "m")


def _pitch(pcm, duration):
    """Peak chroma and strongest midrange MIDI note every 125 ms."""
    size = 4096
    lo, hi = np.searchsorted(rfftfreq(2 * size, 1 / _RATE), [70, 1600])
    frames = np.concatenate([power[:, lo:hi] for power in _spectra(pcm, size, _RATE // 8)])
    chroma = np.zeros((len(frames), 12))
    dominant = []
    floor = frames.sum(axis=1).max() * 1e-5
    for i, frame in enumerate(frames):
        dominant.append(None)
        if frame.sum() <= floor:
            continue
        peaks = find_peaks(frame, height=frame.sum() * .025)[0]
        if not peaks.size:
            continue
        # Sub-bin quadratic interpolation improves low-note discrimination.
        left, mid, right = frame[peaks - 1], frame[peaks], frame[peaks + 1]
        delta = .5 * (left - right) / (left + right - 2 * mid)
        hz = (lo + peaks + delta) * _RATE / (2 * size)
        midi = np.rint(69 + 12 * np.log2(hz / 440)).astype(int)
        chroma[i] = np.bincount(midi % 12, weights=np.sqrt(mid), minlength=12)
        chroma[i] /= chroma[i].sum()
        candidates = np.flatnonzero((hz >= 125) & (hz < 1200))
        if len(candidates):
            dominant[i] = int(midi[candidates[mid[candidates].argmax()]])
    chords = []
    for i in range(0, len(frames), 4):
        label = _harmony(chroma[i:i + 4].sum(axis=0))
        if not chords or label != chords[-1]["label"]:
            chords.append(dict(start=i / 8, label=label))
        chords[-1]["end"] = min(duration, i / 8 + .5)
    return dict(key=_harmony(chroma.sum(axis=0), key=True), chords=chords,
                chroma=chroma.round(6).tolist(), dominant_midi=dominant)


def analyze(audio: Audio) -> dict:
    """Measure channels jointly without letting opposite phases cancel."""
    if audio.rate < 8000:
        raise ValueError("음악적 요소를 분석하려면 8 kHz 이상의 음원이 필요합니다.")
    pcm = audio.pcm if audio.rate == _RATE else soxr.resample(audio.pcm, audio.rate, _RATE)
    if len(pcm) < 1:
        raise ValueError("음악적 요소를 분석할 구간이 너무 짧습니다.")
    duration = float(audio.duration)
    stats, onset = _spectrum(pcm, min(_RATE, audio.rate) // 2)
    return dict(duration=duration, **stats, **_pulse(onset, duration), **_pitch(pcm, duration))


def _tone(a, b):
    if a["spectrum"] is None or b["spectrum"] is None:
        return None
    shared = _EDGES[1:] <= min(a["nyquist"], b["nyquist"])
    x, y = (np.asarray(track["spectrum"])[shared] for track in (a, b))
    if min(x.sum(), y.sum()) <= 0:
        return None
    return float(np.minimum(1., np.sqrt(x / x.sum() * (y / y.sum())).sum()))


def _grid_match(x, y):
    if not x or not y:
        return None
    within = np.abs(np.subtract.outer(x, y)) <= .07
    return float(2 * within.sum() / (len(x) + len(y)))


def _chord_overlap(before, after):
    same, comparable = 0., 0.
    for left in before["chords"]:
        if left["label"] == "N":
            continue
        for right in after["chords"]:
            if right["label"] == "N":
                continue
            overlap = max(0., min(left["end"], right["end"]) - max(left["start"], right["start"]))
            comparable += overlap
            if left["label"] == right["label"]:
                same += overlap
    return same / comparable if comparable else None, comparable


def compare_music(before: dict, after: dict, reference: dict | None = None) -> dict:
    """Compare simultaneous frames only. Leave unavailable evidence unscored."""
    if before["duration"] != after["duration"]:
        raise ValueError("원곡과 변환곡의 비교 구간 길이가 달라졌습니다.")
    x, y = (np.asarray(item["chroma"]) for item in (before, after))
    norms = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = norms > 0
    cosine = (x[valid] * y[valid]).sum(axis=1) / norms[valid]
    pitch = [(a, b) for a, b in zip(before["dominant_midi"], after["dominant_midi"])
             if a is not None and b is not None]
    chord_match, overlap = _chord_overlap(before, after)
    return dict(
        bpm_difference=(abs(before["bpm"] - after["bpm"]) if before["bpm"] and after["bpm"] else None),
        beat_similarity=_grid_match(before["beats"], after["beats"]),
        chroma_similarity=float(np.clip(cosine.mean(), 0, 1)) if cosine.size else None,
        melody_similarity=float(np.mean([a == b for a, b in pitch])) if pitch else None,
        chord_similarity=chord_match,
        key_match=(None if _UNKNOWN in (before["key"], after["key"]) else before["key"] == after["key"]),
        chroma_coverage=float(valid.mean()), melody_coverage=len(pitch) / len(x),
        chord_coverage=overlap / before["duration"], tone_similarity=_tone(before, after),
        reference_before=_tone(before, reference) if reference else None,
        reference_after=_tone(after, reference) if reference else None,
    )
