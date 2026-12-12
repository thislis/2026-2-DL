"""Reference matching at the level of one audible part, in native time."""

from . import propose
from .source import Audio
from .stems import FOUR_PARTS, Stems


def _region(stems, start, end):
    section = slice(round(start * stems.audio.rate), round(end * stems.audio.rate))
    if not all(name in stems.parts for name in FOUR_PARTS):
        raise ValueError("StemFX에는 원곡과 참조곡의 네 파트가 모두 필요합니다.")
    return {name: stems.parts[name][section] for name in FOUR_PARTS}


def style_effect(stems: Stems, reference: Stems, target, start, end, device, checkpoint):
    from . import workers

    if target not in FOUR_PARTS or min(end - start, reference.audio.duration) < 10:
        raise ValueError("StemFX는 한 악기와 10초 이상의 원곡·참조 구간이 필요합니다.")
    stems.ensure_active(target, start, end)
    reference.ensure_active(target, 0, reference.audio.duration)
    predicted = workers.style(
        _region(stems, start, end), stems.audio.rate,
        _region(reference, 0, reference.audio.duration), reference.audio.rate,
        target, device, checkpoint,
    )
    if predicted is None or abs(predicted.gain_db) > 3 or predicted.gain_db == 0:
        return None
    return predicted


def match_candidates(source: Audio, reference: Audio, start, end, *, stems, reference_stems,
                     target, use_model, device, checkpoint):
    """Return editable parameters only. Always render both paths locally."""
    effects, notes = [], []
    direct = propose.reference_effect(source, reference, start, end)
    if direct is not None:
        effects.append(("대역 맞춤", direct))
    if use_model:
        try:
            model = style_effect(stems, reference_stems, target, start, end, device, checkpoint)
            if model is None or model == direct:
                notes.append("StemFX에서 추가로 적용할 수 있는 게인·EQ 설정을 찾지 못했습니다.")
            else:
                effects.append(("StemFX 제한 적용", model))
        except (ValueError, RuntimeError, OSError) as exc:
            notes.append(f"StemFX를 적용하지 못했습니다. {exc}")
    return effects, notes
