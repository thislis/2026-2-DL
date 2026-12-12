"""Audition edits, reject ineffective changes, then score the matched audio."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import time

import numpy as np

from ..inference import service
from ..inference.bundle import json_value
from . import propose
from .measure import match_loudness
from .reference import match_candidates
from .render import Effect, apply_effect
from .source import Audio
from .stems import PART_NAMES, Stems, level_ratio, rms, vocal_overlap


# P95 of the 48 matched constant-gain controls in docs/audio-editing/run-guide.md.
# Scores on other devices, preprocessors or checkpoints have no calibrated floor.
CONTROL_FLOORS = {
    ("e2572badf1a14778ab192f8196e71d877c0fd35738431d1477f4313fb23bb0dd",
     "ba3149b12f10ca6a0e80c69346cdacb22d4a508364aebfbf67818661edc1a0bf", "cpu"):
        0.00010182857513427734,
}


@dataclass(frozen=True)
class Request:
    goal: str
    start: float
    end: float
    target: str = "mix"
    direction: int = 0
    strength: float | None = None
    use_model: bool = False
    protect_vocals: bool = False
    observation: propose.Observation | None = None
    section: str = ""


@dataclass
class Comparison:
    tracks: list[Audio]
    raw: list[Audio]
    record: dict

    def report(self, selection=None):
        return {**self.record, "selection": selection}


def _quiet_checkpoint(state, message):
    pass


def pcm_hash(audio):
    return sha256(audio.pcm).hexdigest()


def describe(effect):
    if effect.kind == "gain":
        return f"레벨 {effect.gain_db:+g} dB"
    kind, shape = ("벨 EQ", "Q") if effect.kind == "bell" else ("하이 셸프", "S")
    return f"{kind} {effect.frequency:,.0f} Hz · {effect.gain_db:+g} dB · {shape} {effect.q:g}"


def _effects(request, source, part, reference, stems, reference_stems, device, checkpoint):
    goal = request.goal
    start, end = request.start, request.end
    strength = request.strength or 1.5
    if goal == "reference":
        return match_candidates(part, reference, start, end, stems=stems,
                                reference_stems=reference_stems, target=request.target,
                                use_model=request.use_model, device=device, checkpoint=checkpoint)
    if goal == "vocal":
        window = slice(round(start * source.rate), round(end * source.rate))
        _, frequency = vocal_overlap(stems.parts["vocals"][window], part.pcm[window], source.rate)
        return [("반주 레벨 낮추기", Effect("gain", -strength)),
                ("겹치는 중역 줄이기", Effect("bell", -strength, frequency))], []
    if goal == "balance":
        directions = [request.direction] if request.direction else [-1, 1]
        return [(PART_NAMES[request.target], Effect("gain", strength * sign)) for sign in directions], []
    if request.observation is None or request.observation.band != goal:
        raise ValueError("선택 구간에 해당 대역의 유효한 소리가 부족합니다.")
    choices = propose.effects(request.observation, request.direction, request.strength)
    label = {"high": "밝기", "low_mid": "저중역"}[goal]
    return [(label, effect) for effect in choices], []


def _change_metric(request, effect, original, part, edited_part, reference, ref_mix):
    start, end = request.start, request.end
    section = slice(round(start * part.rate), round(end * part.rate))
    rest = original.pcm[section] - part.pcm[section]
    before, after = part.pcm[section], edited_part.pcm[section]
    if effect.kind == "gain":
        label = "대상과 나머지의 상대 레벨 (dB)"
        old, new = level_ratio(before, rest), level_ratio(after, rest)
        if request.goal == "reference":
            ref_level = level_ratio(reference.pcm, ref_mix.pcm - reference.pcm)
            return "참조와의 상대 레벨 차이 (dB)", abs(old - ref_level), abs(new - ref_level), -1
    elif request.goal == "vocal":
        old, _ = vocal_overlap(rest, before, part.rate)
        new, _ = vocal_overlap(rest, after, part.rate)
        return "보컬·반주 중역 겹침", old, new, -1
    elif request.goal == "reference":
        old = propose.reference_distance(part, reference, start, end)
        new = propose.reference_distance(edited_part, reference, start, end)
        return "참조와의 대역 차이 (dB)", old, new, -1
    else:
        label = "고역 비중 (dB)" if request.goal == "high" else "저중역 비중 (dB)"
        old = propose.band_db(part, start, end, request.goal)
        new = propose.band_db(edited_part, start, end, request.goal)
    return label, old, new, np.sign(effect.gain_db)


def _check_request(source, request, stems, reference, reference_stems):
    if request.goal not in ("high", "low_mid", "vocal", "balance", "reference"):
        raise ValueError("지원하지 않는 편집 목표입니다.")
    if request.goal in ("high", "low_mid"):
        item = request.observation
        if request.target != "mix" or not item or (item.start, item.end) != (request.start, request.end):
            raise ValueError("해당 구간의 전체 믹스 관찰값이 필요합니다.")
    if request.use_model and request.goal != "reference":
        raise ValueError("StemFX에는 참조곡이 필요합니다.")
    if not 0 <= request.start < request.end <= source.duration or request.end - request.start < .4:
        raise ValueError("유효한 음원 안에서 0.4초 이상 선택하세요.")
    if request.direction not in (-1, 0, 1) or (request.strength is not None and not 0 < request.strength <= 3):
        raise ValueError("편집 강도는 최대 3 dB입니다.")
    if request.protect_vocals and (
        stems is None or stems.origin != "uploaded" or request.target in ("mix", "vocals")
        or "vocals" not in stems.parts
    ):
        raise ValueError("보컬 고정에는 별도로 내보낸 실제 보컬과 반주 트랙이 필요합니다.")
    if request.target != "mix":
        if stems is None:
            raise ValueError("선택한 파트의 스템을 먼저 준비하세요.")
        stems.ensure_active(request.target, request.start, request.end)
    if request.goal == "vocal" and request.target != "backing":
        raise ValueError("보컬 명료도 비교에는 보컬과 반주가 필요합니다.")
    if request.goal == "balance" and request.target == "mix":
        raise ValueError("밸런스를 조절할 파트를 선택하세요.")
    if request.goal == "reference":
        if reference is None or (request.target != "mix" and reference_stems is None):
            raise ValueError("대응하는 참조 음원을 준비하세요.")
        if request.use_model and request.target == "mix":
            raise ValueError("StemFX에 적용할 파트를 선택하세요.")
        if request.target != "mix":
            reference_stems.ensure_active(request.target, 0, reference_stems.audio.duration)


def _render(source, request, stems, reference, reference_stems, device, checkpoint):
    _check_request(source, request, stems, reference, reference_stems)
    part, ref_part = source, reference
    if request.target != "mix":
        part = source.with_pcm(stems.part(request.target))
        if reference_stems is not None:
            ref_part = reference.with_pcm(reference_stems.part(request.target))
    effects, notes = _effects(request, source, part, ref_part, stems, reference_stems, device, checkpoint)
    rendered, variants = [source], []
    for label, effect in effects:
        checkpoint("rendering", f"{label} · {describe(effect)} 적용 중")
        if abs(effect.gain_db) > 3 or not 0 <= effect.frequency < source.rate / 2:
            notes.append(f"{label} 설정이 허용 범위를 벗어났습니다.")
            continue
        version = apply_effect(source, effect, request.start, request.end, part.pcm)
        delta = version.pcm - source.pcm
        first, last = round(request.start * source.rate), round(request.end * source.rate)
        if np.any(delta[:first]) or np.any(delta[last:]):
            raise ValueError("선택 구간 밖의 소리가 바뀌어 편집을 중단했습니다.")
        changed = part.with_pcm(part.pcm + delta)
        metric, before, after, sign = _change_metric(
            request, effect, source, part, changed, ref_part, reference)
        if (before is None or after is None or not np.isfinite([before, after]).all()
                or (after - before) * sign <= 1e-6 or rms(delta[first:last]) < 1e-7):
            notes.append(f"{label} · {describe(effect)}에서 목표 방향의 변화를 확인하기 어려웠습니다.")
            continue
        rendered.append(version)
        variants.append(dict(label=label, description=describe(effect), effect=asdict(effect),
                             metric=metric, before=before, after=after, unchanged_outside=True))
    return rendered, variants, notes


def paired_predictions(bundle, genre, tracks, checkpoint=_quiet_checkpoint, cache=None):
    """Cache only within the caller's session. Never reuse the uploaded prediction."""
    if bundle.config.get("variant") == "neighbors":
        raise ValueError("유사곡 제외 조건을 고정할 수 있는 등급 A 또는 재생 수 모델을 선택하세요.")
    if bundle.kind == "stanine":
        from ..stanine_inference import predict_clip
        output = "expected_grade"
    else:
        predict_clip = service.predict_clip
        output = "predicted_log_listens"
    if cache is None:
        cache = {}
    signature = json.dumps([bundle.manifest, genre, str(bundle.device)], sort_keys=True)
    predictions = []
    for index, track in enumerate(tracks):
        checkpoint("predicting", f"음량 보정 후 재분석 · {index + 1}/{len(tracks)}")
        key = (signature, track.rate, track.pcm.shape, pcm_hash(track))
        if key not in cache:
            clip = service.prepare_clip(track.wav(), bundle, segment_start=0, genre=genre)
            prediction = predict_clip(bundle, clip)
            validation = (clip.valid_samples, clip.valid_frame_mask.tobytes(), clip.genre_id)
            cache[key] = (prediction, validation)
            if len(cache) > 10:
                cache.pop(next(iter(cache)))
        prediction, validation = cache[key]
        if index == 0:
            expected = validation
        elif validation != expected:
            raise ValueError("재분석한 음원의 길이·유효 프레임·장르가 원본과 다릅니다.")
        fields = (output, "clip_hash", "valid_samples", "predicted_listens_inverse",
                  "predicted_grade", "probabilities", "genre_id")
        row = {name: prediction[name] for name in fields if name in prediction}
        row["valid_samples"] = validation[0]
        row["delta"] = 0.0 if not predictions else row[output] - predictions[0][output]
        predictions.append(row)
    return predictions


def compare(audio: Audio, request: Request, bundle, genre, *, stems: Stems | None = None,
            reference: Audio | None = None, reference_stems: Stems | None = None,
            checkpoint=_quiet_checkpoint, cache=None, source_hash=None):
    started = time.monotonic()
    source = stems.audio if stems else audio
    if reference_stems:
        reference = reference_stems.audio
    checkpoint("rendering", "편집 구간과 보호 조건 확인 중")
    raw, variants, notes = _render(source, request, stems, reference, reference_stems,
                                   str(bundle.device), checkpoint)
    record = dict(schema_version=1, source_hash=source_hash, source_pcm=pcm_hash(audio),
                  baseline_pcm=pcm_hash(source), rate=source.rate, start_frame=source.start_frame,
                  frames=len(source.pcm), channels=source.pcm.shape[1], genre=genre,
                  model_id=bundle.model_id, model_hash=bundle.model_hash, device=str(bundle.device),
                  preprocess_hash=bundle.manifest["files"]["preprocess.json"],
                  request=asdict(request), variants=variants, notes=notes, ramp_ms=30)
    if stems:
        record["stems"] = {"origin": stems.origin, **stems.diagnostics}
    if reference:
        record["reference"] = dict(pcm=pcm_hash(reference), start_frame=reference.start_frame,
                                   rate=reference.rate)
        if reference_stems:
            record["reference"]["stems"] = reference_stems.diagnostics
    if request.use_model:
        from . import workers
        record["stemfx"] = workers.version("stemfx")
    if not variants:
        record["decision"] = "keep_original"
        return Comparison([], raw, json_value(record))
    checkpoint("matching", "통합 음량과 트루피크 맞추는 중")
    tracks, levels = match_loudness(raw)
    record["raw_pcm"] = [pcm_hash(track) for track in raw]
    record["matched_pcm"] = [pcm_hash(track) for track in tracks]
    record["levels"] = levels
    record["predictions"] = paired_predictions(bundle, genre, tracks, checkpoint, cache)
    floor = CONTROL_FLOORS.get((record["model_hash"], record["preprocess_hash"], record["device"]))
    if floor is not None:
        record["control_floor"] = floor
        for row in record["predictions"][1:]:
            row["within_control_range"] = abs(row["delta"]) <= floor
    record["elapsed_seconds"] = time.monotonic() - started
    return Comparison(tracks, raw, json_value(record))
