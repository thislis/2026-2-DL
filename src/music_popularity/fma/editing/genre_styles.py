"""Explicit local style controls. Never infer a source label from the audio."""

from dataclasses import asdict, replace
import re

import numpy as np

from . import propose
from .render import Effect, apply_effect, blend
from .stems import rms


# Starting points for a subtle mix audition, not measured genre means.
# Gain in dB at low, mid and high frequency bands.
TONE = {"Electronic": (2.2, -.9, 1.8), "Pop": (.7, 1.3, 1.7),
        "Hip-Hop": (2.5, -.5, -1.1), "Rock": (1., 2., .5),
        "Jazz": (-.4, 1.3, -1.5), "Folk": (-1., 1.7, .9)}
COLORS = {"밝게": (-.5, .3, 2.4), "따뜻하게": (1., 1.3, -1.7),
          "저음 강조": (2.6, -.5, 0.), "부드럽게": (.2, -.8, -2.2)}
_TERMS = {
    "Electronic": ("일렉트로닉", "전자음악", "전자 음악", "electronic", "일렉", "edm"),
    "Hip-Hop": ("힙합", "힙 합", "hip hop", "hip-hop", "hiphop", "로파이", "lofi"),
    "Rock": ("록", "락 음악", "rock"), "Pop": ("팝", "pop"), "Folk": ("포크", "folk"),
    "Jazz": ("재즈", "jazz", "스윙", "swing"),
    "밝게": ("밝", "선명", "맑", "bright", "crisp"),
    "따뜻하게": ("따뜻", "따스", "포근", "warm"),
    "저음 강조": ("저음 강조", "강한 저음", "묵직", "저음이 강", "deep bass", "bass boost"),
    "부드럽게": ("부드", "잔잔", "soft", "mellow"),
}
_SUBTERMS = {"House": "하우스", "Techno": "테크노", "Synthwave": "신스웨이브",
             "Dance Pop": "댄스 팝", "Synth Pop": "신스 팝", "Acoustic Pop": "어쿠스틱 팝",
             "Trap": "트랩", "Boom Bap": "붐뱁", "Lo-fi": "로파이", "Alternative": "얼터너티브",
             "Hard Rock": "하드 록", "Indie Rock": "인디 록", "Swing": "스윙",
             "Smooth Jazz": "스무스 재즈", "Bebop": "비밥", "Folk Pop": "포크 팝",
             "Acoustic": "어쿠스틱"}


def text_styles(text, styles):
    """Read supported explicit keywords in order. Free-form input belongs to Cover."""
    phrase = text.casefold()
    matches = []
    for genre, names in _TERMS.items():
        for word in names:
            pattern = r"(?<![a-z])" + re.escape(word) + r"(?![a-z])" if word.isascii() else re.escape(word)
            match = re.search(pattern, phrase)
            if match:
                matches.append((match.start(), 0, genre, ""))
    for genre, substyles in styles.items():
        for style in substyles:
            for term in (style.casefold(), _SUBTERMS.get(style), "lofi" if style == "Lo-fi" else None):
                if term and term in phrase:
                    matches.append((phrase.index(term), -len(term), genre, style))
    result = {}
    for _, _, name, style in sorted(matches):
        if name not in result or style and not result[name]:
            result[name] = style
    return result


def _reference_curve(reference, bpm, offset):
    # Median level per 16th-note over all complete bars. No reference samples
    # are spliced into the source. Normalize to a bounded accent envelope.
    size = 60. / bpm / 4
    n = int((reference.duration - offset) // (size * 16))
    if n < 1:
        raise ValueError("참조곡의 첫 박 이후에 4/4 한 마디 이상이 필요합니다.")
    cuts = np.rint((offset + size * np.arange(n * 16 + 1)) * reference.rate).astype(int)
    energies = [rms(reference.pcm[a:b]) for a, b in zip(cuts, cuts[1:])]
    profile = np.median(np.reshape(energies, (n, 16)), axis=0)
    db = 20 * np.log10(np.maximum(profile, 1.e-7))
    return np.clip(db - db.mean(), -5., 5.)


def transfer_accents(audio, drums, reference, analysis, ref_analysis, strength):
    bpm = analysis["bpm"]
    ref_bpm = ref_analysis["bpm"]
    if not bpm or not ref_bpm:
        raise ValueError("두 곡의 BPM과 첫 박을 확인하거나 참조 리듬 적용을 해제하세요.")
    accents = _reference_curve(reference, ref_bpm, ref_analysis["downbeat"])
    position = (np.arange(len(audio.pcm)) / audio.rate - analysis["downbeat"]) * (bpm / 15.)
    gain = np.interp(position, np.arange(16) + .5, accents, period=16)
    adjusted = blend(audio, drums * (10 ** (gain[:, None] * strength / 20.) - 1), 0., audio.duration)
    return adjusted, accents.tolist()


def apply_tone(audio, part, styles, strength, reference=None):
    """Apply the allowed tone changes to the selected bus only."""
    if reference is not None:
        baseline = audio.with_pcm(part)
        effect = propose.reference_effect(baseline, reference, 0, audio.duration)
        if effect is None:
            raise ValueError("두 음원의 대역 차이가 작거나 공통 대역이 부족합니다.")
        effects = [replace(effect, gain_db=effect.gain_db * strength)]
    else:
        gains = np.mean([{**TONE, **COLORS}[label] for label in styles], axis=0)
        effects = [Effect(kind, float(db * strength), freq, .8)
                   for (kind, freq), db in zip((("bell", 100), ("bell", 1500), ("shelf", 5000)), gains)
                   if abs(db) > .01 and freq < audio.rate / 2]
    wet = audio.with_pcm(part)
    for effect in effects:
        wet = apply_effect(wet, effect, 0., audio.duration)
    result = audio.with_pcm(audio.pcm + (wet.pcm - part))
    if reference is not None:
        before = propose.reference_distance(baseline, reference, 0, audio.duration)
        after = propose.reference_distance(wet, reference, 0, audio.duration)
        if before is None or after is None or after >= before:
            raise ValueError("참조 대역에 가까워지는 EQ를 찾지 못했습니다. 다른 구간을 선택하세요.")
    return result, [asdict(effect) for effect in effects]
