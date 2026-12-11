"""Listen to a track and inspect its Mel energy without loading a model."""

from hashlib import sha256
import io
from math import ceil

import librosa
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import soundfile as sf
import streamlit as st

from music_popularity.fma.preprocessing.audio import decode_audio
from music_popularity.fma.preprocessing.mel import frame_mask, mel_power
from music_popularity.fma.preprocessing.schema import settings
from music_popularity.fma.gui.views import audio_bytes


@st.cache_data(max_entries=3, show_spinner=False)
def _segment(source, start):
    # A preview can be shorter than the minimum duration used for inference.
    config = settings({"min_duration_sec": 1 / 384000})
    wave, valid, offset, _, _ = decode_audio(source, config, segment_start=start)
    power = mel_power(wave, config)
    hop, rate = config["hop_length"], config["sample_rate"]
    mask = frame_mask(valid, power.shape[1], hop)
    power = power[:, mask]
    peak = power.max()
    db = librosa.power_to_db(power / peak, ref=1.0, amin=1e-8) if peak > 0 else np.full_like(power, -80)
    times = offset + np.flatnonzero(mask) * hop / rate
    samples = np.arange(0, valid, hop)
    low = np.minimum.reduceat(wave[:valid], samples)
    high = np.maximum.reduceat(wave[:valid], samples)
    return audio_bytes(wave[:valid], rate), db, times, low, high, valid / rate


def inspect_audio(source):
    config = settings()
    try:
        if len(source) > config["max_upload_bytes"]:
            raise ValueError("파일 크기가 100 MiB를 초과합니다.")
        info = sf.info(io.BytesIO(source))
        duration = info.frames / info.samplerate
        if not 0 < duration <= config["max_duration_sec"]:
            raise ValueError("재생 가능한 길이의 10분 이하 음원을 선택하세요.")
        st.caption(f"원본 {duration:.2f}초　·　{info.samplerate:,} Hz　·　{info.channels}채널")
        latest = max(0.0, duration - config["duration_sec"])
        start = 0.0
        if latest > 0:
            start = st.slider("분석 시작 위치 (원곡 초)", 0.0, latest,
                              key="preview_start_" + sha256(source).hexdigest(), step=min(0.1, latest))
        with st.spinner("Mel 스펙트로그램 계산 중"):
            audio, db, times, low, high, length = _segment(source, start)
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"음원을 열 수 없습니다. {exc}")
        return

    st.audio(audio, format="audio/wav")
    st.subheader("파형과 Mel 스펙트로그램")
    st.caption(f"원곡 {start:.2f}–{start + length:.2f}초　·　밝을수록 해당 시간·주파수의 에너지가 큽니다.")
    frequencies = librosa.mel_frequencies(n_mels=db.shape[0] + 2, fmin=config["fmin"], fmax=config["fmax"])[1:-1]
    chart = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.22, 0.78], vertical_spacing=0.04)
    chart.add_trace(go.Scatter(x=times, y=high, mode="lines", line=dict(color="#197d72", width=1),
                               hoverinfo="skip"), row=1, col=1)
    chart.add_trace(go.Scatter(x=times, y=low, mode="lines", line=dict(color="#197d72", width=1),
                               fill="tonexty", hoverinfo="skip"), row=1, col=1)
    chart.add_trace(go.Heatmap(
        z=db, x=times, y=frequencies, colorscale="Magma", zmin=-80, zmax=0,
        colorbar=dict(title="상대 dB"),
        hovertemplate="원곡 %{x:.2f}초 · %{y:.0f} Hz<br>%{z:.1f} dB<extra></extra>",
    ), row=2, col=1)
    chart.update_yaxes(title_text="진폭", row=1, col=1)
    chart.update_yaxes(title_text="Mel 중심 주파수 (Hz)", row=2, col=1)
    chart.update_xaxes(title_text="원곡 시간 (초)", row=2, col=1)
    chart.update_layout(height=440, showlegend=False, margin=dict(t=10, b=45, l=60, r=20))
    st.plotly_chart(chart, width="stretch")
    st.caption("22,050 Hz 모노 · 128개 Mel 대역 · 선택 구간의 최대 에너지 기준 0 dB")


def upload_audio():
    upload = st.file_uploader("음원 파일", type=["mp3", "wav", "flac"],
                              max_upload_size=ceil(settings()["max_upload_bytes"] / 1024**2))
    if upload is not None:
        inspect_audio(upload.getvalue())
