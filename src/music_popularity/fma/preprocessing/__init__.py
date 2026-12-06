import hashlib

import numpy as np

from ..contracts import PreparedClip
from .acoustic import extract_acoustic
from .audio import decode_audio
from .mel import frame_mask, log_mel, normalize_mel
from .schema import settings


def normalize_numeric(raw, stats):
    x = np.asarray(raw, dtype=np.float64)
    x = np.where(np.isfinite(x), x, stats["numeric_median"])
    return ((x - stats["numeric_mean"]) / stats["numeric_std"]).astype(np.float32)


def prepare_clip(source, segment_start=None, genre="unknown", preprocess=None, stats=None, genre_vocab=None):
    if stats is None or genre_vocab is None:
        raise ValueError("학습에서 저장한 stats와 genre vocabulary가 필요합니다.")
    c = settings(preprocess)
    waveform, valid, start, source_hash, qa = decode_audio(source, c, segment_start)
    raw = extract_acoustic(waveform, valid, c)
    mel = normalize_mel(log_mel(waveform, c), stats)
    baseline = normalize_mel(log_mel(np.zeros_like(waveform), c), stats)
    gid = int(genre_vocab.get(genre, 0)) if genre != "unknown" else 0
    qa["genre_unknown"] = gid == 0
    qa["outside_three_std_ratio"] = float(np.mean(np.abs(normalize_numeric(raw, stats)) > 3))
    return PreparedClip(waveform=waveform, sample_rate=c["sample_rate"], source_hash=source_hash,
                        clip_hash=hashlib.sha256(waveform.astype("<f4").tobytes()).hexdigest(),
                        segment_start_sec=start, valid_samples=valid, mel=mel, baseline_mel=baseline,
                        x_num=normalize_numeric(raw, stats), x_raw=raw, genre_id=gid, genre=genre,
                        valid_frame_mask=frame_mask(valid), qa=qa)
