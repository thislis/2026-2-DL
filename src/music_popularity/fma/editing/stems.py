"""Aligned production stems and residual-preserving edits of estimated parts."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy import signal

from .source import Audio, read_audio


FOUR_PARTS = ("vocals", "drums", "bass", "other")
PART_NAMES = {
    "vocals": "보컬", "drums": "드럼", "bass": "베이스", "other": "나머지 악기",
    "backing": "반주", "rest": "나머지 파트", "mix": "전체 믹스",
}


def rms(pcm):
    return float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))


@dataclass
class Stems:
    audio: Audio
    parts: dict[str, np.ndarray]
    origin: str
    diagnostics: dict

    def part(self, name):
        if name == "backing" and set(self.parts) == set(FOUR_PARTS):
            return sum(self.parts[key] for key in ("drums", "bass", "other"))
        if name not in self.parts:
            raise ValueError("해당 파트가 포함된 스템 구성을 선택하세요.")
        return self.parts[name]

    def ensure_active(self, name, start, end):
        section = slice(round(start * self.audio.rate), round(end * self.audio.rate))
        target = self.part(name)[section]
        rest = self.audio.pcm[section] - target
        floor = max(1e-6, rms(self.audio.pcm[section]) * .01)
        if min(rms(target), rms(rest)) < floor:
            raise ValueError("선택 구간에 대상과 다른 파트가 함께 들리는 부분이 부족합니다.")
        if self.origin != "uploaded":
            similarity = abs(float(np.mean(target * rest)) / (rms(target) * rms(rest)))
            if similarity > .9:
                raise ValueError("분리한 파트와 나머지 소리가 너무 비슷합니다. 원본 스템을 사용하세요.")


def _check_alignment(audio, total):
    # One common delay is measurable against the master. Individual exports still
    # need the same DAW timeline, since an instrument may start with silence.
    ch = int(np.argmax(np.mean(np.square(audio.pcm), axis=0)))
    original = audio.pcm[:, ch]
    mixed = total[:, ch]
    scale = rms(original) * rms(mixed)
    if scale < 1e-12:
        raise ValueError("원곡 또는 스템 합이 무음이어서 정렬을 확인할 수 없습니다.")
    dot = signal.correlate(mixed, original, mode="full", method="fft")
    peak = int(np.argmax(dot))
    lag = peak - len(original) + 1
    correlation = float(dot[peak] / (len(original) * scale))
    if abs(lag) > 1 or correlation < .35:
        raise ValueError(f"원곡과 스템 합의 정렬을 확인하세요. 최대 상관 위치 {lag:+d}샘플, 상관 {correlation:.2f}")
    return {"lag_samples": lag, "correlation": correlation}


def uploaded_stems(audio: Audio, files: dict[str, bytes]):
    """Load a complete pair or four exports at the same absolute clip offset."""
    names = set(files)
    if names != set(FOUR_PARTS) and names != {"vocals", "backing"} and names != {"drums", "rest"}:
        raise ValueError("보컬과 반주, 드럼과 나머지 또는 네 파트 전체를 넣어 주세요.")
    parts, hashes = {}, {}
    for name, content in files.items():
        stem = read_audio(content, segment_start=audio.start, min_seconds=min(2., audio.duration),
                          duration=audio.duration)
        if stem.rate != audio.rate or stem.pcm.shape != audio.pcm.shape:
            raise ValueError(f"{PART_NAMES[name]}의 샘플레이트·채널·구간 길이를 원곡과 일치시켜 주세요.")
        parts[name] = stem.pcm
        hashes[name] = sha256(content).hexdigest()
    if len(set(hashes.values())) != len(files):
        raise ValueError("같은 스템 파일을 중복으로 넣었습니다.")
    total = sum(parts.values())
    error = float(np.max(np.abs(total - audio.pcm)))
    info = {"hashes": hashes, "max_residual": error, "use_stem_sum": error > 1e-6}
    if info["use_stem_sum"]:
        info.update(_check_alignment(audio, total))
        audio = audio.with_pcm(total)
    return Stems(audio, parts, "uploaded", info)


def separated_stems(audio, backend, device, checkpoint):
    from . import workers

    parts = workers.separate(audio, backend, device, checkpoint)
    if set(parts) != set(FOUR_PARTS):
        raise ValueError("분리 결과에 4개 파트가 모두 필요합니다.")
    if any(p.shape != audio.pcm.shape or not np.isfinite(p).all() for p in parts.values()):
        raise ValueError("분리한 파트의 길이, 채널 또는 샘플 값이 올바르지 않습니다.")
    total = sum(parts.values())
    info = _check_alignment(audio, total)
    info.update(version=workers.version(backend), residual_rms=rms(audio.pcm - total),
                use_stem_sum=False)
    return Stems(audio, parts, backend, info)


def _frame_power(data, rate):
    """Power from 1 to 4 kHz over 50 ms windows, retaining channel energy."""
    size = round(.05 * rate)
    length = len(data) // size
    frames = data[:length * size].reshape(length, size, -1)
    windowed = frames * np.hanning(size)[None, :, None]
    power = np.abs(np.fft.rfft(windowed, axis=1)) ** 2
    freqs = np.fft.rfftfreq(size, 1 / rate)
    return freqs, power.sum(axis=2)


def vocal_overlap(vocals, backing, rate):
    if rate < 10000:
        raise ValueError("보컬 대역 비교에 필요한 샘플레이트가 부족합니다.")
    freqs, left = _frame_power(vocals, rate)
    _, right = _frame_power(backing, rate)
    l_total, r_total = left.sum(axis=1), right.sum(axis=1)
    active = (l_total > l_total.max() * .001) & (r_total > r_total.max() * .001)
    if not active.any():
        raise ValueError("선택한 구간에서 함께 들리는 보컬과 반주를 찾지 못했습니다.")
    overlap = np.minimum(left[active] / l_total[active, None], right[active] / r_total[active, None])
    edges = np.geomspace(1000, 4000, 7)
    scores = [float(overlap[:, (freqs >= low) & (freqs < high)].sum(axis=1).mean())
              for low, high in zip(edges, edges[1:])]
    index = int(np.argmax(scores))
    return sum(scores), round(float(np.sqrt(edges[index] * edges[index + 1])))


def level_ratio(part, rest):
    return float(20 * np.log10(max(rms(part), 1e-10) / max(rms(rest), 1e-10)))
