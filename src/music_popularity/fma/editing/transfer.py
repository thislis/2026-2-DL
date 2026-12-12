"""Render a requested arrangement, then compare the two waveforms at fixed labels."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import time

import numpy as np

from ..inference.bundle import json_value
from . import arrange, cover, music_metrics, workers
from .compare import pcm_hash
from .genre_scores import score_pair
from .genre_styles import apply_tone, transfer_accents, text_styles, TONE
from .measure import match_loudness
from .reference import match_candidates
from .render import apply_effect, blend
from .source import Audio
from .stems import Stems, rms


@dataclass(frozen=True)
class Transfer:
    mode: str  # genre, reference or text
    engine: str  # mix, arrange, stemfx or cover
    target: str | None = None
    style: str = ""
    prompt: str = ""
    strength: float = .55
    parts: tuple[str, ...] = ()
    protect: tuple[str, ...] = ()
    bpm: float | None = None
    downbeat: float = 0.
    seed: int = 42

    @property
    def needs_stems(self):
        return self.engine in ("arrange", "stemfx") or "vocals" in self.protect


@dataclass
class Result:
    tracks: list[Audio]
    converted: Audio
    clips: list
    report: dict


def _validate(spec, audio, stems, reference):
    if spec.mode not in ("genre", "reference", "text") or spec.engine not in ("mix", "arrange", "stemfx", "cover"):
        raise ValueError("전환 방식과 처리 방법을 확인하세요.")
    if spec.engine == "stemfx" and (spec.mode != "reference" or len(spec.parts) != 1
                                   or spec.parts[0] not in ("drums", "bass", "other")):
        raise ValueError("참조 음색을 가져올 악기 하나를 선택하세요.")
    if not 0 < spec.strength <= 1 or not 0 <= spec.downbeat < audio.duration:
        raise ValueError("전환 강도와 첫 박을 확인하세요.")
    if spec.bpm is not None and not 30 <= spec.bpm <= 300:
        raise ValueError("BPM은 30~300 사이로 입력하세요.")
    if spec.mode == "reference" and reference is None:
        raise ValueError("참조곡이 필요합니다.")
    if spec.mode != "reference" and reference is not None:
        raise ValueError("참조곡 방식에서만 참조 음원을 사용할 수 있습니다.")
    if not set(spec.protect) <= {"vocals", "bpm", "chords", "melody"}:
        raise ValueError("지원하는 보존 항목을 선택하세요.")
    if spec.mode == "text" and not spec.prompt.strip():
        raise ValueError("원하는 스타일을 입력하세요.")
    if spec.mode == "genre":
        if not spec.target:
            raise ValueError("변환할 장르를 선택하세요.")
        if spec.target not in TONE and spec.engine != "cover":
            raise ValueError("이 장르는 생성형 Cover에서 지원합니다.")
        if spec.style and spec.style not in arrange.STYLES.get(spec.target, ()):
            raise ValueError("목표 장르와 세부 스타일이 맞지 않습니다.")
    if spec.needs_stems and stems is None:
        raise ValueError("이 설정에는 원곡의 스템이 필요합니다.")
    if not set(spec.parts) <= {"drums", "bass", "other", "tone"}:
        raise ValueError("변경할 파트가 올바르지 않습니다.")
    if spec.engine == "arrange" and not spec.parts:
        raise ValueError("변경할 파트를 하나 이상 선택하세요.")


def _cover_mix(source, spec, before, stems, reference, checkpoint):
    dry = stems.part("backing") if "vocals" in spec.protect else source.pcm
    prompt = spec.prompt.strip() or " ".join(x for x in (spec.style, spec.target) if x) or "Match the reference style"
    if "melody" in spec.protect:
        prompt += ". Preserve the original melody."
    if "chords" in spec.protect:
        prompt += ". Keep the original chord progression."
    if "bpm" in spec.protect:
        prompt += ". Preserve tempo and downbeats."
    if rms(dry) < 1.e-6:
        raise ValueError("선택한 반주가 너무 작아 생성할 수 없습니다.")
    wet, info = cover.generate(source.with_pcm(dry), prompt=prompt, strength=spec.strength,
                               seed=spec.seed, bpm=spec.bpm if "bpm" in spec.protect else None,
                               key=before["key"] if "chords" in spec.protect and before["key"] != "미확인" else "",
                               checkpoint=checkpoint, reference=reference,
                               instrumental="vocals" in spec.protect)
    return blend(source, wet.pcm - dry, 0., source.duration), info


def _instrument_tone(spec, stems, ref_stems, device, checkpoint):
    """Transfer just one audible part and retain the residual of the mix."""
    target, = spec.parts
    source = stems.audio
    stems.ensure_active(target, 0, source.duration)
    ref_stems.ensure_active(target, 0, ref_stems.audio.duration)
    dry = stems.part(target)
    candidates, notes = match_candidates(
        source.with_pcm(dry), ref_stems.audio.with_pcm(ref_stems.part(target)), 0, source.duration,
        stems=stems, reference_stems=ref_stems, target=target, use_model=True,
        device=device, checkpoint=checkpoint)
    for method, effect in reversed(candidates):
        if effect.frequency >= source.rate / 2:
            continue
        scaled = replace(effect, gain_db=effect.gain_db * spec.strength)
        converted = apply_effect(source, scaled, 0., source.duration, dry)
        if method == "대역 맞춤":
            notes = [f"{' '.join(notes)} 같은 악기의 대역 맞춤 EQ를 적용했습니다.".strip()]
        return converted, dict(method=method, target=target, effect=asdict(scaled),
                               version=workers.version("stemfx"), notes=notes)
    raise ValueError("같은 악기의 유효한 참조 효과를 찾지 못했습니다. 다른 악기나 참조 구간을 선택하세요.")


def _render(source, spec, stems, before, reference, ref_analysis, checkpoint):
    if spec.engine == "cover":
        return _cover_mix(source, spec, before, stems, reference, checkpoint)
    styles = {}
    if spec.mode == "genre":
        styles = {spec.target: spec.style}
    if spec.mode == "text":
        styles = text_styles(spec.prompt, arrange.STYLES)
        if not styles:
            raise ValueError("로컬에서 지원하는 장르나 음색 키워드를 넣어 주세요.")
    notes = []
    info = dict(styles=styles, notes=notes)
    parts = tuple(p for p in spec.parts if p != "tone")
    current = source
    if spec.engine == "arrange" and parts:
        if not spec.bpm:
            raise ValueError("리듬 전환을 위해 원곡의 BPM과 첫 박을 지정해 주세요.")
        if reference:
            if parts != ("drums",):
                raise ValueError("참조 리듬은 드럼에 적용할 수 있습니다.")
            stems.ensure_active("drums", 0, source.duration)
            current, info["accents_db"] = transfer_accents(
                source, stems.part("drums"), reference,
                dict(bpm=spec.bpm, downbeat=spec.downbeat), ref_analysis, spec.strength)
        else:
            profiles = [name for name in styles if name in arrange.STYLES]
            if not profiles:
                raise ValueError("드럼·베이스 재편곡에 사용할 장르 키워드가 필요합니다.")
            # Sum independent changes against ONE dry signal. Equal weighting
            # keeps the total replacement amount bounded for mixed prompts.
            delta = np.zeros_like(source.pcm)
            info["arrangements"] = []
            for name in profiles:
                checkpoint("rendering", f"{name} 리듬과 악기 음색 적용 중")
                variant, detail = arrange.arrange(
                    source, stems, genre=name, style=styles[name], strength=spec.strength, parts=parts,
                    bpm=spec.bpm, downbeat=spec.downbeat, seed=spec.seed, checkpoint=checkpoint)
                delta += (variant.pcm - source.pcm) / len(profiles)
                info["arrangements"].append(detail)
                for part, reason in detail["skipped"].items():
                    notes.append(f"{name} · {part} 변경 보류 · {reason}")
            current = source.with_pcm(source.pcm + delta)
    if "tone" in spec.parts or spec.engine == "mix":
        checkpoint("rendering", "음색과 대역 균형 조절 중")
        bus = current.pcm
        if "vocals" in spec.protect:
            bus = stems.part("backing") + (current.pcm - source.pcm)
        try:
            current, info["eq"] = apply_tone(current, bus, styles, spec.strength, reference)
        except ValueError as exc:
            if current is source:
                raise
            notes.append(str(exc))
    return current, info


def _summarize(measures):
    return {k: measures[k] for k in ("bpm", "beat_confidence", "downbeat", "downbeat_reliable",
                                     "key", "chords", "centroid_hz", "bass_ratio", "high_ratio",
                                     "dynamic_range_db", "crest_db")}


def _warnings(spec, metrics):
    messages = []
    for flag, key, label in (("melody", "melody_similarity", "주요 음높이"),
                             ("chords", "chord_similarity", "화음")):
        if flag in spec.protect:
            value = metrics[key]
            if value is None or metrics["chord_coverage" if flag == "chords" else "melody_coverage"] < .5:
                messages.append(f"{label} 비교가 가능한 구간이 부족합니다.")
            elif value < .8:
                messages.append(f"{label} 추정 일치율이 80% 미만입니다. 원곡이 유지됐는지 들어 보세요.")
    if "bpm" in spec.protect and (metrics["bpm_difference"] is None or metrics["bpm_difference"] > 2):
        messages.append("두 음원의 추정 BPM이 2 넘게 다르거나 판별하기 어렵습니다. 박자를 확인하세요.")
    return messages


def transform(audio, spec: Transfer, bundle, genre, *, before=None, stems: Stems | None = None,
              reference: Audio | None = None, ref_stems: Stems | None = None, checkpoint=lambda *_: None):
    started = time.monotonic()
    _validate(spec, audio, stems, reference)
    if spec.target and not bundle.genre_vocab.get(spec.target):
        raise ValueError("예측 모델에 등록된 목표 장르를 선택하세요.")
    source = stems.audio if spec.needs_stems else audio
    if (source.rate, source.pcm.shape, source.start_frame) != (audio.rate, audio.pcm.shape, audio.start_frame):
        raise ValueError("스템과 원곡의 분석 위치가 일치하지 않습니다.")
    checkpoint("analyzing", "템포와 음높이 분석 중")
    if before is None or source is not audio:
        before = music_metrics.analyze(source)
    ref = music_metrics.analyze(reference) if reference else None
    if spec.engine == "stemfx":
        if ref_stems is None or reference.duration < 10:
            raise ValueError("두 곡의 네 파트와 10초 이상 참조 구간이 필요합니다.")
        current, details = _instrument_tone(spec, stems, ref_stems, str(bundle.device), checkpoint)
    else:
        current, details = _render(source, spec, stems, before, reference, ref, checkpoint)
    if rms(current.pcm - source.pcm) < max(1.e-7, rms(source.pcm) * 1.e-5):
        raise ValueError("유효한 음원 변화가 없습니다. 다른 파트나 스타일을 선택하세요.")
    checkpoint("matching", "두 음원의 음량과 트루피크 확인 중")
    tracks, levels = match_loudness([source, current])
    if rms(tracks[1].pcm - tracks[0].pcm) < 1.e-7:
        raise ValueError("음량을 맞추고 나니 구별할 변화가 없어 원곡을 유지합니다.")
    checkpoint("analyzing", "전환 전후의 리듬·화음과 음색 비교 중")
    after = music_metrics.analyze(current)
    metrics = music_metrics.compare_music(before, after, ref)
    warnings = _warnings(spec, metrics)
    warnings.extend(details.get("notes", []))
    scores, clips = score_pair(bundle, tracks, genre, spec.target, checkpoint)
    report = dict(schema="genre-transfer/1", source_pcm=pcm_hash(audio), baseline_pcm=pcm_hash(source),
                  model_id=bundle.model_id, model_hash=bundle.model_hash, device=str(bundle.device),
                  preprocess_hash=bundle.manifest["files"]["preprocess.json"], source_genre=genre,
                  request=asdict(spec), start_frame=source.start_frame, rate=source.rate,
                  channels=source.pcm.shape[1], frames=len(source.pcm), applied=details,
                  levels=levels, matched_pcm=[pcm_hash(t) for t in tracks], native_pcm=pcm_hash(current),
                  before=_summarize(before), after=_summarize(after), preservation=metrics,
                  warnings=warnings, scores=scores, elapsed_seconds=time.monotonic() - started)
    if reference:
        report["reference"] = dict(pcm=pcm_hash(reference), start_frame=reference.start_frame,
                                   rate=reference.rate, analysis=_summarize(ref))
        if ref_stems is not None:
            report["reference"]["stems"] = dict(origin=ref_stems.origin, **ref_stems.diagnostics)
    if spec.needs_stems:
        report["stems"] = dict(origin=stems.origin, **stems.diagnostics)
        if stems.diagnostics["use_stem_sum"]:
            warnings.append("원곡 마스터와 스템 합이 달라 최종 비교에서는 스템 합을 기준으로 사용했습니다.")
        if "vocals" in spec.protect:
            report["vocals"] = dict(pcm=sha256(stems.part("vocals")).hexdigest(),
                                    level_rms=rms(stems.part("vocals")), excluded_from_edit=True,
                                    estimated=stems.origin != "uploaded")
    return Result(tracks, current, clips, json_value(report))
