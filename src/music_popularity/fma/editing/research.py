"""Offline drum arrangement and listener-driven gain/EQ experiments."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .render import Effect, apply_effect, blend
from .source import Audio, read_audio
from .stems import Stems, rms


def midi_drums(pattern: Path, samples: dict[int, Path], audio: Audio,
               bpm: float, bars: int) -> Audio:
    """Render user-supplied one-shots at their MIDI note-on positions in 4/4."""
    try:
        import mido
    except ImportError as exc:
        raise ValueError("MIDI 입력에는 uv run --with mido 옵션이 필요합니다.") from exc
    _, frame_count = drum_region(audio, 0, bpm, bars)
    sequence = mido.MidiFile(pattern)
    if sequence.type == 2 or sequence.ticks_per_beat <= 0:
        raise ValueError("한 타임라인을 쓰는 0·1형 PPQN MIDI 파일이 필요합니다.")
    data = np.zeros((frame_count, audio.pcm.shape[1]), np.float32)
    kit = {}
    ticks = 0
    for event in mido.merge_tracks(sequence.tracks):
        ticks += event.time
        if event.type == "time_signature" and (event.numerator, event.denominator) != (4, 4):
            raise ValueError("4/4 박자의 MIDI 패턴을 선택하세요.")
        if event.type == "set_tempo" and abs(mido.tempo2bpm(event.tempo) - bpm) > .01:
            raise ValueError("MIDI 템포와 지정한 BPM이 다릅니다.")
        if event.type != "note_on" or not event.velocity:
            continue
        first = round(ticks / sequence.ticks_per_beat * 60 / bpm * audio.rate)
        if first >= len(data):
            raise ValueError("지정한 마디 밖에 MIDI 음표가 있습니다.")
        if event.note not in samples:
            raise ValueError(f"MIDI 음표 {event.note}에 해당하는 드럼 샘플이 필요합니다.")
        if event.note not in kit:
            sound = read_audio(samples[event.note], 0, min_seconds=0, duration=frame_count / audio.rate)
            if sound.rate != audio.rate or sound.pcm.shape[1] > data.shape[1]:
                raise ValueError("샘플은 원곡과 같은 샘플레이트이고 모노 또는 같은 채널 수여야 합니다.")
            kit[event.note] = sound.pcm
        hit = kit[event.note][:len(data) - first]
        data[first:first + len(hit)] += hit * (event.velocity / 127)
    return Audio(data, audio.rate)


def _beat_hits(pcm, rate, bpm, bars):
    """A conservative onset check on the supplied beat grid, not BPM estimation."""
    step = max(1, round(rate * .01))
    bins = len(pcm) // step
    energy = np.mean(pcm[:bins * step].reshape(bins, -1).astype(np.float64) ** 2, axis=1)
    attacks = np.diff(np.sqrt(energy), prepend=0)
    times = np.arange(bins) * step / rate
    offsets = np.arange(bars * 4) * 60 / bpm
    tolerance = min(.06, 0.15 * 60 / bpm)
    active = times[attacks > max(1e-6, .05 * attacks.max())]
    hits = [bool(np.any(abs(active - offset) <= tolerance)) for offset in offsets]
    if not all(hits[::4]) or sum(hits) < len(hits) // 2:
        raise ValueError("마디 첫 박과 전체 박의 절반 이상에서 드럼 어택을 확인할 수 없습니다.")
    return hits


def drum_region(audio: Audio, start: float, bpm: float, bars: int) -> tuple[int, int]:
    if not np.isfinite(bpm) or bpm <= 0 or bars not in (1, 2):
        raise ValueError("양의 BPM과 한두 마디를 지정하세요.")
    duration = bars * 4 * 60 / bpm
    if not 0 <= start or duration < 0.4 or start + duration > audio.duration:
        raise ValueError("교체할 마디가 너무 짧거나 분석 구간을 벗어났습니다.")
    first = round(start * audio.rate)
    return first, first + round(duration * audio.rate)


def replace_drums(stems: Stems, loop: Audio, start: float, bpm: float, bars: int):
    """Keep all other tracks fixed and blend a beat-aligned drum difference."""
    source = stems.audio
    first, last = drum_region(source, start, bpm, bars)
    if stems.origin != "uploaded" or "drums" not in stems.parts:
        raise ValueError("원본에서 내보낸 드럼 스템을 준비하세요.")
    stems.ensure_active("drums", first / source.rate, last / source.rate)
    old = stems.parts["drums"][first:last]
    if loop.rate != source.rate or loop.pcm.shape != old.shape:
        raise ValueError(f"드럼 루프는 원곡과 같은 채널·샘플레이트, 정확히 {len(old)}프레임이어야 합니다.")
    old_hits = _beat_hits(old, source.rate, bpm, bars)
    new_hits = _beat_hits(loop.pcm, source.rate, bpm, bars)
    scale = rms(old) / rms(loop.pcm)
    delta = np.zeros_like(source.pcm)
    delta[first:last] = loop.pcm * scale - old
    output = blend(source, delta, first / source.rate, last / source.rate)
    if rms(output.pcm[first:last] - source.pcm[first:last]) < 1e-7:
        raise ValueError("기존 드럼과 교체본의 소리 차이가 너무 작습니다.")
    return output, dict(bars=bars, bpm=bpm, first=first, stop=last, scale=scale,
                        original_hits=old_hits, replacement_hits=new_hits)


_SETTINGS = np.array(list(product((-3., -1.5, 0., 1.5, 3.), repeat=2)))
_ORIGINAL = _SETTINGS.tolist().index([0., 0.])
_GRID = [i for i, pair in enumerate(_SETTINGS) if i != _ORIGINAL and np.all(pair % 3 == 0)]


def _bayesian_choice(votes, incumbent, available):
    """Laplace approximation to a GP with pairwise logistic observations."""
    differences = _SETTINGS[:, None, :] - _SETTINGS[None, :, :]
    kernel = np.exp(-np.sum(differences ** 2, axis=2) / (2 * 2.0 ** 2))
    features = np.linalg.cholesky(kernel + np.eye(len(kernel)) * 1e-6)
    design = np.stack([features[winner] - features[loser] for winner, loser in votes])

    def objective(weights):
        margins = design @ weights
        loss = 0.5 * weights @ weights + np.logaddexp(0, -margins).sum()
        gradient = weights - design.T @ expit(-margins)
        return loss, gradient

    fit = minimize(objective, np.zeros(len(kernel)), method="L-BFGS-B", jac=True)
    if not fit.success:
        raise ValueError("쌍별 선호 추정이 수렴하지 않았습니다.")
    probabilities = expit(design @ fit.x)
    curvature = probabilities * (1 - probabilities)
    precision = np.eye(len(kernel)) + (design.T * curvature) @ design
    changes = features[available] - features[incumbent]
    variance = np.sum(changes * np.linalg.solve(precision, changes.T).T, axis=1)
    upper_bound = changes @ fit.x + np.sqrt(np.maximum(0, variance))
    return available[int(np.argmax(upper_bound.round(10)))]


def preference_round(answers: str, method: str = "gp", seed: int = 42):
    """Replay up to eight answers (A/B/=) and return the next randomized pair."""
    if method not in ("gp", "grid") or len(answers) > len(_GRID) or set(answers) - set("AB="):
        raise ValueError("선호 응답은 A·B·= 중 하나씩 최대 8개입니다.")
    rng = np.random.default_rng(seed)
    order = rng.permutation(_GRID)
    votes, tested = [], {_ORIGINAL}
    incumbent = _ORIGINAL
    for index, fixed in enumerate(order):
        available = [i for i in range(len(_SETTINGS)) if i not in tested]
        challenger = int(fixed)
        if method == "gp" and votes:
            challenger = _bayesian_choice(votes, incumbent, available)
        tested.add(challenger)
        pair = [incumbent, challenger]
        rng.shuffle(pair)
        if index == len(answers):
            return _SETTINGS[pair].tolist()
        answer = answers[index]
        if answer != "=":
            winner = 0 if answer == "A" else 1
            incumbent = pair[winner]
            votes.append((incumbent, pair[1 - winner]))
    return [_SETTINGS[incumbent].tolist()]


def preference_edit(stems: Stems, start: float, end: float, gain: float, eq: float):
    """Apply a drum level and 2.5 kHz bell as a single delta with one boundary ramp."""
    stems.ensure_active("drums", start, end)
    drums = stems.audio.with_pcm(stems.parts["drums"])
    filtered = apply_effect(drums, Effect("bell", eq, 2500), start, end)
    level = 10 ** (gain / 20)
    raised = apply_effect(stems.audio, Effect("gain", gain), start, end, drums.pcm)
    return raised.with_pcm(raised.pcm + level * (filtered.pcm - drums.pcm))
