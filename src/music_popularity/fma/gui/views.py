"""Plots use physical clip time and the actual Mel centre frequencies."""

import numpy as np


def audio_bytes(waveform, sample_rate):
    """Encode without Streamlit's per-clip normalization (also supports silence)."""
    import io
    import soundfile as sf
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(np.asarray(waveform, dtype=np.float32), -1, 1), sample_rate,
             format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def axes(bundle, clip):
    import librosa
    settings = bundle.preprocess.get("audio", bundle.preprocess)
    times = np.arange(clip.mel.shape[-1]) * settings.get("hop_length", 512) / clip.sample_rate
    frequencies = librosa.mel_frequencies(n_mels=clip.mel.shape[-2] + 2,
                                          fmin=settings.get("fmin", 0),
                                          fmax=settings.get("fmax", clip.sample_rate / 2), htk=False)[1:-1]
    return times, frequencies


def heatmap(values, times, frequencies, title, signed=False):
    import plotly.graph_objects as go
    values = np.asarray(values)
    options = dict(colorscale="Magma", zmin=0) if not signed else dict(colorscale="RdBu_r", zmid=0)
    if signed:
        bound = max(float(np.max(np.abs(values))), 1e-12)
        options.update(zmin=-bound, zmax=bound)
    chart = go.Figure(go.Heatmap(z=values, x=times, y=frequencies, **options,
                                colorbar=dict(title="기여도"),
                                hovertemplate="클립 %{x:.2f}초<br>%{y:.0f} Hz<br>%{z:.5g}<extra></extra>"))
    chart.update_layout(title=title, xaxis_title="제공된 클립 내부 시간 (초)",
                        yaxis_title="Mel 중심 주파수 (Hz)", height=420, margin=dict(l=60, r=30, t=50, b=45))
    return chart


def feature_chart(result):
    import plotly.graph_objects as go
    values = np.asarray(result.get("values", []))
    names = result.get("feature_names", result.get("group_names", [str(i) for i in range(len(values))]))
    order = np.argsort(-np.abs(values))[:20]
    remainder = float(values.sum() - values[order].sum())
    labels = ["기준값"] + [names[i] for i in order] + ["기타 특성 합", "예측값"]
    changes = [float(result.get("base_value", 0))] + values[order].tolist() + [remainder, 0]
    measures = ["absolute"] + ["relative"] * (len(order) + 1) + ["total"]
    chart = go.Figure(go.Waterfall(x=changes, y=labels, measure=measures, orientation="h",
                                  increasing=dict(marker_color="#b9363c"),
                                  decreasing=dict(marker_color="#315ea8"),
                                  totals=dict(marker_color="#636a77")))
    chart.update_layout(xaxis_title="기준값 + 로그 예측 기여도", height=max(400, len(labels) * 25),
                        yaxis=dict(autorange="reversed"),
                        margin=dict(l=10, r=20, t=20, b=45))
    return chart


def cam_overlay(raw_mel, values, times, frequencies, opacity=.65):
    import plotly.graph_objects as go
    chart = go.Figure(go.Heatmap(z=raw_mel, x=times, y=frequencies, colorscale="Greys",
                                showscale=False, hoverinfo="skip"))
    chart.add_trace(go.Heatmap(z=values, x=times, y=frequencies, colorscale="Magma", zmin=0,
                               zmax=max(float(np.max(values)), 1e-12), opacity=opacity,
                               colorbar=dict(title="양의 CAM"),
                               hovertemplate="클립 %{x:.2f}초<br>%{y:.0f} Hz<br>%{z:.5g}<extra></extra>"))
    chart.update_layout(title="원본 log-Mel 위의 Grad-CAM", xaxis_title="제공된 클립 내부 시간 (초)",
                        yaxis_title="Mel 중심 주파수 (Hz)", height=420)
    return chart


def top_intervals(importance, times, valid_mask, duration=.5, count=3):
    importance = np.asarray(importance)
    valid = np.asarray(valid_mask, dtype=bool)
    bins = np.floor(np.asarray(times) / duration).astype(int)
    scored = [(float(np.sum(importance[(bins == i) & valid])), i) for i in np.unique(bins[valid])]
    selected = sorted(i for score, i in sorted(scored, reverse=True)[:count] if score > 0)
    intervals = []
    for index in selected:
        start, end = index * duration, (index + 1) * duration
        if intervals and np.isclose(intervals[-1][1], start):
            intervals[-1] = (intervals[-1][0], end)
        else:
            intervals.append((start, end))
    return intervals
