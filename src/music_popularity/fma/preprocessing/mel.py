import librosa
import numpy as np

from .schema import settings


def mel_power(waveform, config=None):
    c = settings(config)
    return librosa.feature.melspectrogram(
        y=waveform, sr=c["sample_rate"], n_fft=c["n_fft"], hop_length=c["hop_length"],
        win_length=c["n_fft"], window="hann", center=True, pad_mode="constant",
        power=2, n_mels=c["n_mels"], fmin=c["fmin"], fmax=c["fmax"], htk=False, norm="slaney")


def log_mel(waveform, config=None):
    c = settings(config)
    # The same quantization is applied both offline and online.
    mel = np.log(np.maximum(mel_power(waveform, c), c["log_floor"])).astype(np.float16)
    if mel.shape != (128, 1292) or not np.isfinite(mel).all():
        raise ValueError(f"Mel schema 불일치: {mel.shape}")
    return mel


def frame_mask(valid_samples, frames=1292, hop_length=512):
    return np.arange(frames) * hop_length < valid_samples


def normalize_mel(mel, stats):
    return ((np.asarray(mel, dtype=np.float32) - np.asarray(stats["mel_mean"], dtype=np.float32)[:, None])
            / np.asarray(stats["mel_std"], dtype=np.float32)[:, None])[None].astype(np.float32)
