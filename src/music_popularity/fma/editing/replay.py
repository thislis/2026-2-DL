"""Reproduce a saved comparison using its actual effect settings and original PCM."""

from .compare import pcm_hash
from .measure import match_loudness
from .render import Effect, apply_effect
from .source import read_audio
from .stems import separated_stems, uploaded_stems


def replay(source, report, *, files=None, checkpoint=lambda *_: None):
    """Verify every rendered PCM hash before returning any audio for export."""
    if report.get("schema_version") != 1 or report.get("ramp_ms") != 30:
        raise ValueError("지원하지 않는 편집 설정 버전입니다.")
    if not 1 <= len(report.get("variants", [])) <= 2 or "matched_pcm" not in report:
        raise ValueError("재현할 수 있는 후보와 PCM 해시가 필요합니다.")
    audio = read_audio(source, report["start_frame"] / report["rate"])
    if (audio.rate != report["rate"] or len(audio.pcm) != report["frames"]
            or audio.pcm.shape[1] != report["channels"] or pcm_hash(audio) != report["source_pcm"]):
        raise ValueError("원곡과 저장된 구간이 일치하지 않습니다.")
    target = report["request"]["target"]
    part = None
    if target != "mix":
        info = report["stems"]
        if info["origin"] == "uploaded":
            stems = uploaded_stems(audio, files or {})
            if info["hashes"] != stems.diagnostics["hashes"]:
                raise ValueError("처음 사용했던 스템 파일을 선택하세요.")
        else:
            from . import workers
            backend = info["origin"]
            if backend not in ("htdemucs", "scnet") or workers.version(backend) != info["version"]:
                raise ValueError("처음 사용한 분리 모델과 버전을 확인하세요.")
            stems = separated_stems(audio, backend, report["device"], checkpoint)
        audio, part = stems.audio, stems.part(target)
    if pcm_hash(audio) != report["baseline_pcm"]:
        raise ValueError("재현용 기준 음원이 일치하지 않습니다.")
    raw = [audio]
    for variant in report["variants"]:
        effect = Effect(**variant["effect"])
        if abs(effect.gain_db) > 3:
            raise ValueError("저장된 변화량이 허용 범위를 벗어났습니다.")
        raw.append(apply_effect(audio, effect, report["request"]["start"], report["request"]["end"], part))
    matched, _ = match_loudness(raw)
    for tracks, key in ((raw, "raw_pcm"), (matched, "matched_pcm")):
        if [pcm_hash(t) for t in tracks] != report[key]:
            raise ValueError("재현한 PCM이 저장된 결과와 다릅니다. 설정·분리 장치·실행 환경을 확인하세요.")
    return raw, matched
