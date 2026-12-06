"""Eleven acoustic feature families, reduced on valid frame centers."""

import librosa
import numpy as np

from .mel import frame_mask, mel_power
from .schema import GROUPS, settings


def extract_acoustic(waveform, valid_samples, config=None):
    c = settings(config)
    sr, hop, fft = c["sample_rate"], c["hop_length"], c["n_fft"]
    magnitude = np.abs(librosa.stft(waveform, n_fft=fft, hop_length=hop,
                                    win_length=fft, window="hann", center=True, pad_mode="constant"))
    power = magnitude ** 2
    cqt = np.abs(librosa.cqt(waveform, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"),
                            n_bins=84, bins_per_octave=12, tuning=0, filter_scale=1, norm=1,
                            sparsity=0.01, window="hann", scale=True, pad_mode="constant", res_type="soxr_hq"))
    chroma_cqt = librosa.feature.chroma_cqt(C=cqt, sr=sr, hop_length=hop, fmin=librosa.note_to_hz("C1"),
                                          norm=np.inf, threshold=0, tuning=0, n_chroma=12, n_octaves=7, bins_per_octave=12)
    values = {
        "chroma_stft": librosa.feature.chroma_stft(S=power, sr=sr, n_fft=fft, hop_length=hop,
                                                  norm=np.inf, tuning=0, n_chroma=12),
        "chroma_cqt": chroma_cqt,
        "chroma_cens": librosa.feature.chroma_cens(C=cqt, sr=sr, hop_length=hop,
                                                  fmin=librosa.note_to_hz("C1"), tuning=0,
                                                  n_chroma=12, n_octaves=7, bins_per_octave=12,
                                                  norm=2, win_len_smooth=41, smoothing_window="hann"),
        "mfcc": librosa.feature.mfcc(S=librosa.power_to_db(mel_power(waveform, c), ref=1.0, amin=1e-10, top_db=80),
                                     sr=sr, n_mfcc=20, dct_type=2, norm="ortho", lifter=0),
        "tonnetz": librosa.feature.tonnetz(chroma=chroma_cqt, sr=sr),
        "spectral_contrast": librosa.feature.spectral_contrast(S=magnitude, sr=sr, n_fft=fft,
                                                               fmin=200, n_bands=6, quantile=0.02, linear=False),
        "rms": librosa.feature.rms(S=magnitude, frame_length=fft, hop_length=hop, center=True, pad_mode="constant"),
        "zero_crossing_rate": librosa.feature.zero_crossing_rate(waveform, frame_length=fft,
                                                                 hop_length=hop, center=True, threshold=0,
                                                                 ref_magnitude=None, zero_pos=True),
        "spectral_centroid": librosa.feature.spectral_centroid(S=magnitude, sr=sr, n_fft=fft, hop_length=hop),
        "spectral_bandwidth": librosa.feature.spectral_bandwidth(S=magnitude, sr=sr, n_fft=fft, hop_length=hop, norm=True, p=2),
        "spectral_rolloff": librosa.feature.spectral_rolloff(S=magnitude, sr=sr, n_fft=fft, hop_length=hop, roll_percent=0.85),
    }
    result = []
    for name, dimensions in GROUPS.items():
        matrix = values[name]
        if matrix.shape != (dimensions, 1292):
            raise ValueError(f"{name} shape 불일치: {matrix.shape}")
        valid = matrix[:, frame_mask(valid_samples, matrix.shape[1], hop)]
        for row in valid:
            result.extend((np.mean(row), np.std(row, ddof=0)))
    result = np.asarray(result, dtype=np.float32)
    if result.shape != (148,) or not np.isfinite(result).all():
        raise ValueError("T148 추출 실패: shape 또는 finite 검사 오류")
    return result
