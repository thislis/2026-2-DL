"""Native-rate, unpadded PCM for listening and editing the model's excerpt."""

from dataclasses import dataclass
import io
from pathlib import Path

import numpy as np
import soundfile as sf

from ..preprocessing.schema import DEFAULTS


@dataclass(frozen=True, eq=False)
class Audio:
    pcm: np.ndarray
    rate: int
    start_frame: int = 0

    def __post_init__(self):
        data = np.ascontiguousarray(self.pcm, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] not in (1, 2) or not len(data):
            raise ValueError("편집에는 비어 있지 않은 모노·스테레오 음원이 필요합니다.")
        if not np.isfinite(data).all():
            raise ValueError("음원 샘플에 NaN/Inf가 있습니다.")
        if not isinstance(self.rate, (int, np.integer)) or not 0 < self.rate <= 384000:
            raise ValueError("지원 범위를 벗어난 샘플레이트입니다.")
        if not isinstance(self.start_frame, (int, np.integer)) or self.start_frame < 0:
            raise ValueError("시작 프레임은 0 이상의 정수여야 합니다.")
        object.__setattr__(self, "pcm", data)

    @property
    def duration(self) -> float:
        return len(self.pcm) / self.rate

    @property
    def start(self) -> float:
        return self.start_frame / self.rate

    def with_pcm(self, pcm: np.ndarray) -> "Audio":
        if pcm.shape != self.pcm.shape:
            raise ValueError("편집으로 원본의 길이 또는 채널 수가 바뀌었습니다.")
        return Audio(pcm, self.rate, self.start_frame)

    def wav(self) -> bytes:
        """Preserve the exact model input, including any peaks above unity."""
        output = io.BytesIO()
        sf.write(output, self.pcm, self.rate, format="WAV", subtype="FLOAT")
        return output.getvalue()


def read_audio(source, segment_start=None, *, min_seconds=29.0, max_seconds=600.0,
               duration=30.0) -> Audio:
    """Apply the model's crop on the original sample grid, before downmixing."""
    limit = DEFAULTS["max_upload_bytes"]
    if isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            source = stream.read(limit + 1)
    elif hasattr(source, "getvalue"):
        source = source.getvalue()
    if not isinstance(source, bytes):
        raise ValueError("파일 경로 또는 업로드 bytes가 필요합니다.")
    if len(source) > limit:
        raise ValueError("음원 파일이 업로드 크기 제한을 초과합니다.")
    if not np.isfinite(duration) or duration <= 0 or duration < min_seconds:
        raise ValueError("편집 구간 길이를 확인하세요.")
    try:
        with sf.SoundFile(io.BytesIO(source)) as sound:
            rate = sound.samplerate
            if sound.channels not in (1, 2) or rate > 384000:
                raise ValueError("편집에는 384 kHz 이하의 모노·스테레오 음원이 필요합니다.")
            seconds = len(sound) / rate
            if not min_seconds <= seconds <= max_seconds:
                raise ValueError(f"음원 길이는 {min_seconds:g}–{max_seconds:g}초여야 합니다.")
            start = max(0.0, (seconds - duration) / 2) if segment_start is None else float(segment_start)
            if not np.isfinite(start) or not 0 <= start <= seconds - min_seconds:
                raise ValueError(f"선택 구간에 유효한 음원이 {min_seconds:g}초 이상 있어야 합니다.")
            first = round(start * rate)
            sound.seek(first)
            pcm = sound.read(round(duration * rate), dtype="float32", always_2d=True)
    except RuntimeError as exc:
        raise ValueError(f"음원을 디코딩할 수 없습니다: {exc}") from exc
    if len(pcm) < round(min_seconds * rate):
        raise ValueError("선택 구간에서 읽은 유효 음원이 너무 짧습니다.")
    return Audio(pcm, rate, first)
