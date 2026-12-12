"""Synchronized, local-only auditioning of loudness-matched edits."""

from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import streamlit as st

from ..editing.source import Audio


def _player_html(tracks: list[Audio], start: float, end: float, key: str, *, transfer=False) -> str:
    if not 2 <= len(tracks) <= 3:
        raise ValueError("원곡과 편집본 한두 개를 선택하세요.")
    original = tracks[0]
    if not 0 <= start < end <= original.duration:
        raise ValueError("청취 구간이 원곡의 범위를 벗어났습니다.")
    rate = min(48000, original.rate)
    encoded = []
    for track in tracks:
        if (track.rate != original.rate or track.start_frame != original.start_frame
                or track.pcm.shape != original.pcm.shape):
            raise ValueError("비교 음원의 재생 위치와 채널을 확인하세요.")
        pcm = track.pcm
        if rate != track.rate:
            import soxr
            pcm = soxr.resample(pcm, track.rate, rate)
        # The browser preview uses interleaved PCM16. Analysis keeps native float PCM.
        samples = np.clip(np.rint(pcm * 32768), -32768, 32767).astype("<i2")
        encoded.append(b64encode(samples.tobytes()).decode("ascii"))

    stride = max(1, len(original.pcm) // 1200)
    envelope = np.mean(original.pcm ** 2, axis=1)
    indices = np.arange(0, len(envelope), stride)
    peaks = np.add.reduceat(envelope, indices) / np.diff(indices, append=len(envelope))
    peaks /= max(peaks.max(), 1e-12)
    config = dict(start=float(start), end=float(end), offset=float(original.start), transfer=bool(transfer),
                  rate=int(rate), channels=original.pcm.shape[1], tracks=encoded,
                  peaks=peaks.round(4).tolist())
    script = Path(__file__).with_suffix(".js").read_text(encoding="utf-8")
    # Only numbers, base64 and a digest are embedded, never user-controlled HTML.
    return (_PLAYER + '<script id="audio" type="application/json" data-key="'
            + sha256(key.encode()).hexdigest() + '">' + json.dumps(config, allow_nan=False)
            + "</script><script>" + script + "</script></body></html>")


def render_player(tracks: list[Audio], start: float, end: float, *, key: str, transfer=False) -> None:
    html = _player_html(tracks, start, end, key, transfer=transfer)
    if hasattr(st, "iframe"):
        st.iframe(html, height="content", tab_index=0, alt="원곡과 편집본 비교 듣기")
    else:
        from streamlit.components.v1 import html as iframe_html
        iframe_html(html, height=200, tab_index=0)


_PLAYER = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
* { box-sizing: border-box; }
body { margin:0; font:14px/1.4 system-ui, 'Malgun Gothic', sans-serif; color:#f5fff9; }
main { background:#102d2b; padding:16px 18px; border-radius:16px; }
.controls, .time, #tracks { display:flex; align-items:center; gap:6px; }
.controls { gap:12px; flex-wrap:wrap; }
#tracks { padding:3px; border-radius:10px; background:#051c1b; }
button { border:0; border-radius:8px; cursor:pointer; white-space:nowrap;
         background:transparent; color:#cee1d8; padding:7px 14px; font:inherit; font-weight:600; }
button:hover { background:#2d5852; }
button[aria-pressed=true] { color:#102d2b; background:#ddff94; }
#play { display:grid; place-items:center; background:#ddff94; width:40px; height:40px;
        padding:0; border-radius:50%; }
#play::before { content:''; margin-left:3px; border:solid transparent; border-width:8px 0 8px 13px;
                border-left-color:#102d2b; }
#play.playing::before { width:5px; height:14px; margin-left:0; border:solid #102d2b;
                        border-width:0 4px; }
#current { font-size:16px; font-weight:600; font-variant-numeric:tabular-nums; }
#region { margin-left:auto; padding:7px 10px; border:1px solid #60867d; }
#region[aria-pressed=true] { background:#26473c; border-color:#afda81; color:#ddff94; }
.wave { position:relative; margin:14px 0 6px; height:58px; }
canvas { width:100%; height:100%; display:block; }
input { position:absolute; inset:0; margin:0; width:100%; height:100%; cursor:pointer;
        appearance:none; background:transparent; }
input::-webkit-slider-thumb { appearance:none; width:3px; height:58px; background:#fff; }
input::-moz-range-thumb { width:3px; height:58px; background:#fff; border:0; }
:focus-visible { outline:2px solid white; outline-offset:2px; }
.time { justify-content:space-between; color:#c2d9d3; font-size:12px; font-variant-numeric:tabular-nums; }
#edit { color:#ddff94; }
#error { color:#ffd1b6; }
@media(max-width:425px) {
    main { padding:12px; }
    .controls { gap:7px; }
    button, #region { padding:7px 9px; font-size:13px; }
    #current { margin-left:auto; font-size:14px; }
    #region { margin-left:0; }
    .time { font-size:11px; }
}
</style></head><body>
<main>
  <div class="controls">
    <button id="play" aria-label="재생"></button>
    <div id="tracks" role="group" aria-label="같은 위치에서 버전 전환"></div>
    <output id="current" aria-live="off"></output>
    <button id="region" aria-pressed="true">구간 반복</button>
  </div>
  <div class="wave">
    <canvas aria-hidden="true"></canvas>
    <input type="range" min="0" step="0.01" value="0" aria-label="재생 위치">
  </div>
  <div class="time"><span id="left"></span><span id="edit"></span><span id="right"></span></div>
  <div id="error" role="alert"></div>
</main>
"""
