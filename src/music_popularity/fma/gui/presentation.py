"""Listener-facing presentation of FMA play counts and measured song sections."""
import csv
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from ..inference.bundle import file_hash
from .views import audio_bytes, top_intervals


@st.cache_data(max_entries=3, show_spinner=False)
def catalog(path, modified):
    with open(path, encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        columns = list(zip(next(reader), next(reader)))
        title = columns.index(("track", "title"))
        artist = columns.index(("artist", "name"))
        next(reader)
        return {int(row[0]): " · ".join(x for x in (row[title], row[artist]) if x)
                for row in reader if row and row[0].isdigit()}


@st.cache_data(max_entries=3, show_spinner=False)
def reference_counts(path, modified, expected_hash):
    if file_hash(Path(path)) != expected_hash:
        return None
    frame = pd.read_parquet(path, columns=["split", "listens"])
    values = frame.loc[frame.split.eq("training"), "listens"].to_numpy(dtype=float)
    return np.sort(values[np.isfinite(values) & (values >= 0)])


def count_label(value):
    return f"{max(0, value):,.0f}회" if value is not None and np.isfinite(value) else "계산 불가"


def estimate_card(title, count, reference=None, actual=None, genre=None, *, interval=None):
    compare = ""
    range_label = ""
    if interval:
        range_label = (f'<span>예측 범위 {count_label(interval["lower"])} ~ {count_label(interval["upper"])}</span>')
    if reference is not None and len(reference) and count is not None and np.isfinite(count):
        top = 100 * (len(reference) - np.searchsorted(reference, count, side="left")) / len(reference)
        rank = "상위 1% 이내" if top < 1 else f"상위 {int(np.ceil(top))}%"
        compare = f"""<section><small>예상 인기 순위</small><strong>{rank}</strong>
          <span>FMA 학습곡 {len(reference):,}곡의 재생 수 기준</span>
          <div class="position"><i style="left:{100-top:.2f}%"></i></div>
          <div class="ends"><span>적게 재생</span><span>많이 재생</span></div></section>"""
    details = []
    if reference is not None and len(reference):
        details.append(f"비교곡 중앙값 {count_label(np.median(reference))}")
    if actual is not None:
        details.append(f"이 곡의 실제 기록 {count_label(actual)}")
    if interval:
        details.append(f'목표 포함률 {interval["target_coverage"]:.0%} · 보정에 쓰지 않은 FMA 아티스트의 '
                       f'{interval["evaluation_tracks"]:,}곡 중 실제 재생 수 포함 {interval["evaluation_coverage"]:.1%} · '
                       f'실제 재생 수 상위 10% 곡에서는 {interval["top_decile_coverage"]:.1%}')
    st.html(f"""<style>
    .track-result {{background:#102d2b;color:#fcfbef;padding:clamp(20px,3vw,40px);border-radius:18px;margin-bottom:14px;}}
    .track-result h2 {{color:#fcfbef;margin:0 0 20px;padding:0;font-size:clamp(20px,2.4vw,32px);overflow-wrap:anywhere}}
    .track-result .metrics {{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(220px,100%),1fr));gap:24px}}
    .track-result small,.track-result span {{display:block;color:#cee1d8;font-size:14px}}
    .track-result strong {{display:block;color:#ddff94;font-size:clamp(32px,4vw,52px);line-height:1.25;font-variant-numeric:tabular-nums}}
    .track-result .position {{position:relative;height:5px;background:#57827b;margin:14px 4px 4px}}
    .track-result .position i {{position:absolute;top:50%;transform:translate(-50%,-50%);background:#ddff94;border:2px solid #102d2b;border-radius:50%;width:14px;height:14px}}
    .track-result .ends {{display:flex;justify-content:space-between}} .track-result .ends span {{font-size:12px}}
    </style><div class="track-result"><h2>{escape(title)}</h2><div class="metrics"><section>
    <small>예상 재생 수</small><strong>{count_label(count)}</strong>{range_label}
    <span>{escape(genre or "장르 미지정")} · FMA 누적 청취 기준</span></section>{compare}</div></div>""")
    if details:
        st.caption("　·　".join(details))


def listening_section(clip, cam, hop):
    import plotly.graph_objects as go
    valid = np.asarray(clip.valid_frame_mask, dtype=bool)
    times = np.arange(len(valid)) * hop / clip.sample_rate
    duration = clip.valid_samples / clip.sample_rate
    importance = np.maximum(np.asarray(cam["values"]), 0).sum(axis=0)
    picks = top_intervals(importance, times, valid, duration=1.0, count=1)
    if not picks:
        st.caption("이 곡에서는 재생 수 예측을 높이는 구간이 뚜렷하게 나타나지 않았습니다.")
        return
    start, end = picks[0]
    end = min(duration, end)
    offset = clip.segment_start_sec
    st.subheader("모델이 주목한 구간")
    st.write(f"원곡 **{offset + start:.1f}–{offset + end:.1f}초**에서 재생 수 예측을 높이는 반응이 가장 컸습니다.")
    fig = go.Figure(go.Scatter(x=offset+times[valid], y=importance[valid]/importance[valid].max(),
                               fill="tozeroy", line=dict(color="#138577", width=2),
                               hovertemplate="%{x:.1f}초 · 상대 강도 %{y:.0%}<extra></extra>"))
    fig.add_vrect(x0=offset+start, x1=offset+end, fillcolor="#f9a72e", opacity=.42, line_width=0)
    fig.update_layout(height=130, margin=dict(t=8,b=25,l=4,r=8), xaxis=dict(ticksuffix="초"),
                      yaxis=dict(visible=False), showlegend=False)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar":False})
    left, right = max(0, start-1), min(duration, end+1)
    st.caption(f"앞뒤 맥락과 함께 듣기 · 원곡 {offset+left:.1f}–{offset+right:.1f}초")
    st.audio(audio_bytes(clip.waveform[int(left*clip.sample_rate):int(right*clip.sample_rate)], clip.sample_rate))
