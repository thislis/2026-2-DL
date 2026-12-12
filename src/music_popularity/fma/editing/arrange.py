"""Beat-aligned local arrangements of isolated parts at the original sample rate.

The grid assumes constant-tempo 4/4. A synthesized kit follows the drum stem's
section dynamics. Bass harmonics follow the source waveform, preserving note
timings and pitches without needing a monophonic transcription.
"""

from dataclasses import dataclass
import math

import numpy as np
from scipy import signal

from .render import blend
from .source import Audio
from .stems import PART_NAMES, Stems, rms


@dataclass(frozen=True)
class _Groove:
    # Positions in sixteenths. Hats repeat each quarter, with x as an accent,
    # c closed and o open. Swing delays offbeat eighths by a fraction of a beat.
    kicks: tuple[int, ...]
    snares: tuple[int, ...]
    hats: str
    swing: float
    drive: float
    duck: float


_FOUR = (0, 4, 8, 12)
_BACKBEAT = (4, 12)
_PATTERNS = {
    "Electronic": {
        "House": _Groove(_FOUR, _BACKBEAT, "c-o-", .02, 1.6, .52),
        "Techno": _Groove(_FOUR, (4, 11, 12), "ccxc", 0, 2.1, .64),
        "EDM": _Groove(_FOUR, _BACKBEAT, "--o-", 0, 2.4, .74),
        "Synthwave": _Groove((0, 6, 8, 10), _BACKBEAT, "x-c-", 0, 1.3, .35),
    },
    "Pop": {
        "Dance Pop": _Groove(_FOUR, _BACKBEAT, "x-cc", 0, 1.35, .31),
        "Synth Pop": _Groove((0, 3, 6, 8, 14), _BACKBEAT, "c-x-", 0, 1.7, .40),
        "Acoustic Pop": _Groove((0, 6, 8), _BACKBEAT, "x-c-", .03, .75, .1),
    },
    "Hip-Hop": {
        "Trap": _Groove((0, 3, 7, 10, 14), (8,), "xcxc", 0, 1.9, .3),
        "Boom Bap": _Groove((0, 3, 6, 10), _BACKBEAT, "x-c-", .074, 1.35, .17),
        "Lo-fi": _Groove((0, 7, 10), _BACKBEAT, "x-c-", .11, .85, .2),
    },
    "Rock": {
        "Alternative": _Groove((0, 2, 8, 10), _BACKBEAT, "x-c-", 0, 1.7, .08),
        "Hard Rock": _Groove((0, 2, 6, 8, 9, 10, 14), _BACKBEAT, "x-o-", 0, 2.3, .1),
        "Indie Rock": _Groove((0, 6, 8, 11), (4, 12, 15), "x-cc", .02, 1.25, .06),
    },
    "Jazz": {
        "Swing": _Groove((0, 8), (4, 10, 12), "x---x-c-", 1 / 6, .65, .08),
        "Smooth Jazz": _Groove((0, 6, 10), _BACKBEAT, "x-c-", .065, .85, .11),
        "Bebop": _Groove((0, 7, 10), (4, 6, 12, 14), "x---x-o-", .135, .72, .07),
    },
    "Folk": {
        "Acoustic": _Groove((0, 8), _BACKBEAT, "--c-", .035, .6, .06),
        "Folk Pop": _Groove((0, 6, 8, 14), _BACKBEAT, "x-c-", .04, .9, .12),
    },
}
STYLES = {genre: tuple(profiles) for genre, profiles in _PATTERNS.items()}


def _hit(name, rate, genre, style, rng):
    """Build a short one-shot with a tuned body, noisy attack and finite release."""
    light = genre in ("Folk", "Jazz") or style == "Acoustic Pop"
    soft = light or style == "Lo-fi"
    t = np.arange(round(rate * .68)) / rate
    noise = rng.standard_normal(len(t))

    def filtered(cutoff, kind):
        sos = signal.butter(2, min(cutoff, .42 * rate), kind, fs=rate, output="sos")
        return signal.sosfilt(sos, noise)

    if name == "kick":
        fundamental = 75 if light else 63 if genre == "Rock" else 48
        decay = .067 if light else .135 if genre == "Hip-Hop" else .095
        phase = 2 * np.pi * (fundamental * t + 2.4 * (1 - np.exp(-t / .014)))
        body = np.sin(phase) + .17 * np.sin(2 * phase)
        sound = body * np.exp(-t / decay) + .15 * filtered(3700, "lowpass") * np.exp(-t / .008)
        sound = np.tanh(sound * (1.05 if soft else 1.55)) * (.62 if light else 1.)
    elif name == "snare":
        pitch = 233 if light else 184
        body = np.sin(2 * np.pi * pitch * t) + .45 * np.sin(2 * np.pi * pitch * 1.55 * t)
        decay = .12 if genre == "Jazz" else .085 if genre == "Rock" else .055
        tail = filtered(750, "highpass") * np.exp(-t / decay)
        if genre in ("Electronic", "Pop") and not light:
            # Several closely spaced transients suggest a layered clap.
            for delay in (.009, .017, .026):
                tail += noise * np.exp(-np.maximum(0, t - delay) / .006) * (t >= delay) * .8
        sound = (.29 * body * np.exp(-t / .046) + .23 * tail) * (.58 if light else 1.)
    else:
        decay = .19 if genre == "Jazz" or name == "open" else .039
        air = filtered(6800, "highpass")
        if genre == "Jazz":
            for pitch in (2020, 2960, 3750, 5690, 7280):
                if pitch < rate * .45:
                    air += .105 * np.sin(2 * np.pi * pitch * t)
        sound = air * np.exp(-t / decay) * (.095 if light else .125)
    if soft:
        sos = signal.butter(2, min(.4 * rate, 5400), fs=rate, output="sos")
        sound = signal.sosfilt(sos, sound)
    envelope = (1 - np.exp(-t / .00045)) * np.minimum(1., (.68 - t) / .025)
    return (sound * envelope).astype(np.float32)


def _events(groove, bpm, downbeat, duration):
    """Anchor every event to the same absolute beat grid, including partial bars."""
    beat = 60 / bpm
    first = math.floor((-downbeat - .68) / beat * 4)
    last = math.ceil((duration - downbeat) / beat * 4)
    for index in range(first, last):
        bar, step = divmod(index, 16)
        swing = groove.swing if step % 4 == 2 else 0.
        time = downbeat + beat * (index / 4 + swing)
        if step in groove.kicks:
            yield time, "kick", 1. if step == 0 else .9 if step % 4 == 0 else .78
        if step in groove.snares:
            yield time, "snare", .98 if step % 4 == 0 else .6
        elif bar % 4 == 3 and step in (14, 15):
            yield time, "snare", .51 if step == 14 else .68
        hat = groove.hats[step % len(groove.hats)]
        if hat != "-":
            yield time, "open" if hat == "o" else "hat", .93 if hat in "xo" else .58


def _stamp(target, hit, first, gain):
    start = max(0, first)
    stop = min(first + len(hit), len(target))
    if stop > start:
        target[start:stop] += hit[start - first:stop - first, None] * gain


def _drums(dry, rate, events, genre, style, seed, beat):
    rng = np.random.default_rng(seed)
    kit = {name: _hit(name, rate, genre, style, rng) for name in ("kick", "snare", "open", "hat")}
    output = np.zeros_like(dry)
    for time, name, velocity in events:
        pan = {"kick": 0, "snare": .04, "hat": -.17, "open": -.21}[name]
        level = velocity * rng.uniform(.9, 1.06)
        levels = np.array([1 - pan, 1 + pan], np.float32) * level if dry.shape[1] == 2 else level
        _stamp(output, kit[name], round(time * rate), levels)

    # A quiet intro or break in the original drum track should stay quiet.
    size = max(1, round(beat * rate))
    starts = np.arange(0, len(dry), size)
    counts = np.diff(starts, append=len(dry))
    power = np.add.reduceat(np.mean(dry * dry, axis=1), starts) / counts
    envelope = np.interp(np.arange(len(dry)), starts + counts / 2, np.sqrt(power))
    output *= envelope[:, None].astype(np.float32)
    return output


def _filter(pcm, rate, cutoff, kind):
    sos = signal.butter(2, min(.42 * rate, cutoff), kind, fs=rate, output="sos")
    return signal.sosfiltfilt(sos, pcm, axis=0).astype(np.float32)


def _bass(dry, rate, groove, pulse, genre):
    # Even/odd partials from the isolated low end track its own note changes.
    low = _filter(_filter(dry, rate, 26, "highpass"), rate, 240, "lowpass")
    scale = max(rms(low), .1 * rms(dry))
    phase = low / scale * groove.drive
    odd = np.tanh(phase)
    even = _filter(odd * odd, rate, 30, "highpass")
    wet = odd + (.5 if genre in ("Jazz", "Folk") else .23) * even
    return _filter(wet, rate, 1250, "lowpass") * (1 - groove.duck * pulse)


def _backing(dry, rate, groove, pulse, genre, style):
    # Zero-phase tone changes and beat-synced pumping leave the timeline intact.
    warm = genre in ("Folk", "Jazz") or style in ("Lo-fi", "Acoustic Pop", "Boom Bap")
    crossover = 2100 if warm else 3400
    low = _filter(dry, rate, crossover, "lowpass")
    bright = .33 if warm else 1.48
    wet = low + bright * (dry - low)
    if genre == "Rock":
        # Limit the saturation input to the midrange to reduce aliasing.
        band = _filter(_filter(dry, rate, 220, "highpass"), rate, rate * .09, "lowpass")
        level = max(rms(band), .1 * rms(dry))
        wet += .67 * (level * np.tanh(groove.drive * band / level) - band)
    if warm:
        return wet * (1 + .18 * pulse)
    return wet * (1 - groove.duck * pulse)


def _match_part(dry, wet):
    """Match part RMS with soft peak control. The caller matches full mixes in LUFS."""
    level = rms(wet)
    if level < 1e-10:
        return None
    wet = wet * (rms(dry) / level)
    peak = max(float(np.max(np.abs(dry))), 3 * rms(dry))
    return peak * np.tanh(wet / peak)


def arrange(audio: Audio, stems: Stems, *, genre: str, style: str = "", strength: float,
            parts: tuple[str, ...], bpm: float, downbeat: float, seed: int = 42,
            checkpoint=lambda *_: None) -> tuple[Audio, dict]:
    """Replace selected parts by difference, keeping unselected stems and residual."""
    if genre not in STYLES or (style and style not in STYLES[genre]):
        raise ValueError("지원하는 장르와 세부 스타일을 선택하세요.")
    style = style or STYLES[genre][0]
    groove = _PATTERNS[genre][style]
    if not 30 <= bpm <= 300 or not 0 <= downbeat < audio.duration:
        raise ValueError("30~300 BPM과 분석 구간 안의 첫 박 위치를 선택하세요.")
    if not 0 <= strength <= 1 or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("전환 강도와 시드를 확인하세요.")
    if not parts or not set(parts) <= {"drums", "bass", "other"} or len(set(parts)) != len(parts):
        raise ValueError("드럼, 베이스, 반주 중 변경할 파트를 선택하세요.")
    if (audio.rate != stems.audio.rate or audio.start_frame != stems.audio.start_frame
            or audio.pcm.shape != stems.audio.pcm.shape):
        raise ValueError("원곡과 스템의 샘플레이트, 시간 위치, 채널을 확인하세요.")

    events = list(_events(groove, bpm, downbeat, audio.duration))
    info = dict(genre=genre, style=style, bpm=float(bpm), downbeat=float(downbeat),
                strength=float(strength), seed=int(seed), parts={}, skipped={})
    if strength == 0:
        return audio, info
    rate = audio.rate
    beat = 60 / bpm
    pulse = np.zeros((len(audio.pcm), 1), dtype=np.float32)
    t = np.arange(round(beat * rate)) / rate
    curve = np.exp(-5 * t / beat) * (1 - np.exp(-t / .004))
    for time, name, velocity in events:
        if name == "kick":
            _stamp(pulse, curve, round(time * rate), velocity)
    np.minimum(pulse, 1., out=pulse)
    delta = np.zeros_like(audio.pcm)
    floor = max(1e-6, rms(audio.pcm) * .01)
    for part in parts:
        checkpoint("rendering", f"{PART_NAMES[part]} · {style} 편곡 중")
        dry = stems.part(part)
        if dry.shape != audio.pcm.shape or not np.isfinite(dry).all():
            raise ValueError("선택한 스템의 길이, 채널, 샘플 값을 확인하세요.")
        if rms(dry) < floor:
            info["skipped"][part] = "파트 음량 부족"
            continue
        if stems.origin in ("htdemucs", "scnet"):
            try:
                stems.ensure_active(part, 0, audio.duration)
            except ValueError as exc:
                info["skipped"][part] = str(exc)
                continue
        if part == "drums":
            wet = _drums(dry, rate, events, genre, style, seed, beat)
        elif part == "bass":
            wet = _bass(dry, rate, groove, pulse, genre)
        else:
            wet = _backing(dry, rate, groove, pulse, genre, style)
        replacement = _match_part(dry, wet)
        if replacement is None:
            info["skipped"][part] = "변경할 신호 부족"
            continue
        change = (replacement - dry) * strength
        delta += change
        info["parts"][part] = dict(original_rms=rms(dry), replacement_rms=rms(replacement),
                                   change_rms=rms(change))
    if "drums" in info["parts"]:
        info["parts"]["drums"]["kick_seconds"] = [
            float(time) for time, name, _ in events if name == "kick" and 0 <= time < audio.duration
        ]
    return blend(audio, delta, 0, audio.duration), info
