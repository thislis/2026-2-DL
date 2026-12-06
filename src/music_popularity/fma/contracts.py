"""Target-free inference input; all times are relative to the selected clip."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class PreparedClip:
    waveform: np.ndarray
    sample_rate: int
    source_hash: str
    clip_hash: str
    segment_start_sec: float
    valid_samples: int
    mel: np.ndarray
    baseline_mel: np.ndarray
    x_num: np.ndarray
    x_raw: np.ndarray
    genre_id: int
    genre: str
    valid_frame_mask: np.ndarray
    qa: dict[str, Any] = field(default_factory=dict)
