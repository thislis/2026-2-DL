"""Upload a track and select an FMA popularity grade or play-count model."""

import argparse
from hashlib import sha256
from html import escape
from math import ceil
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from ..common import file_hash
from ..preprocessing.schema import settings
from ..stanine_inference import DEFAULT_BUNDLE
from . import app as count_app
from .views import audio_bytes, axes, cam_overlay, feature_chart, heatmap, top_intervals


METHODS = {
    "gradcam": "주목한 구간 · Grad-CAM",
    "ig": "음원의 기여 · IG",
    "group-shap": "특성별 기여 · SHAP",
}
GROUP_LABELS = {
    "chroma_stft": "음높이 분포 (STFT)", "chroma_cqt": "음높이 분포 (CQT)",
    "chroma_cens": "음높이 변화 (CENS)", "mfcc": "음색 (MFCC)", "tonnetz": "화성 구조",
    "spectral_contrast": "주파수 대역 간 대비", "rms": "음량 에너지",
    "zero_crossing_rate": "영교차율", "spectral_centroid": "소리의 밝기",
    "spectral_bandwidth": "주파수 대역 폭", "spectral_rolloff": "고역 에너지 경계",
    "genre": "장르", "similar_tracks": "유사곡 통계",
}


@st.cache_resource(max_entries=2, show_spinner=False)
def _load_bundle(path, device, manifest_hash):
    from ..stanine_inference import load_bundle

    return load_bundle(path, device)


def _grade_card(title, prediction):
    grade = prediction["predicted_grade"]
    low, high = prediction["grade_count_min"], prediction["grade_count_max"]
    count_range = f"{low:,}회 이상" if high is None else f"{low:,}~{high:,}회"
    scale = "".join(
        f'<span class="{"selected" if index == grade else ""}">{index}</span>'
        for index in range(1, 10)
    )
    st.html(f"""<style>
    .stanine-card {{background:#153635; color:#f5f5ea; border-radius:16px; padding:clamp(18px,3vw,36px);}}
    .stanine-card h2 {{margin:0 0 18px; padding:0; color:#f5f5ea; font-size:1.35rem; overflow-wrap:anywhere;}}
    .stanine-card .values {{display:flex; flex-wrap:wrap; align-items:end; gap:14px 44px;}}
    .stanine-card small {{display:block; color:#d2e1d8; font-size:.91rem;}}
    .stanine-card strong {{color:#deff9e; font-size:clamp(2rem,4vw,3.2rem); line-height:1.2;}}
    .stanine-card .range {{font-size:clamp(1.4rem,3vw,2.2rem);color:#fff;}}
    .stanine-card .scale {{display:grid; grid-template-columns:repeat(9,1fr); gap:4px; margin-top:20px;}}
    .stanine-card .scale span {{text-align:center; background:#315351; border-radius:3px; padding:4px;}}
    .stanine-card .scale .selected {{background:#deff9e; color:#153635; font-weight:bold;}}
    </style><section class="stanine-card"><h2>{escape(title)}</h2><div class="values">
    <div><small>예상 인기 등급</small><strong>{grade}등급</strong></div>
    <div><small>이 등급의 FMA 누적 재생 수 구간</small><strong class="range">{count_range}</strong></div>
    </div><div class="scale" aria-label="1등급부터 9등급까지의 위치">{scale}</div></section>""")
    st.caption("FMA 학습곡을 기준으로 9등급이 가장 높습니다.")
    with st.expander("등급별 모델 확률"):
        probabilities = prediction["probabilities"]
        colors = ["#197d72" if number == grade else "#8aaba5" for number in range(1, 10)]
        chart = go.Figure(go.Bar(
            x=list(range(1, 10)), y=probabilities, marker_color=colors,
            text=[f"{value:.1%}" for value in probabilities], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}등급 · %{y:.1%}<extra></extra>",
        ))
        chart.update_layout(height=245, margin=dict(l=8, r=8, t=20, b=20),
                            xaxis=dict(dtick=1, ticksuffix="등급"),
                            yaxis=dict(tickformat=".0%", range=[0, min(1.0, max(probabilities) * 1.25)]))
        st.plotly_chart(chart, width="stretch", config={"displayModeBar": False})
        st.caption("예상 등급은 모델의 누적확률 50% 경계에서 정합니다.")


def _sound_evidence(bundle, clip, method, result):
    times, frequencies = axes(bundle, clip)
    valid = np.asarray(clip.valid_frame_mask, dtype=bool)
    values = np.asarray(result["values"])
    if method == "gradcam":
        importance = np.maximum(values, 0).sum(axis=0)
        raw = clip.mel[0] * bundle.stats["mel_std"][:, None] + bundle.stats["mel_mean"][:, None]
        chart = cam_overlay(raw[:, valid], values[:, valid], times[valid], frequencies)
        st.caption("밝은 색은 이 음원의 기대 등급을 높이는 방향으로 CNN이 강하게 반응한 부분입니다. 색은 상대 강도입니다.")
    else:
        importance = np.abs(values).sum(axis=0)
        chart = heatmap(values[:, valid], times[valid], frequencies, "무음 기준 음원의 기여", signed=True)
        chart.data[0].colorbar.title.text = "기대 등급 기여"
        st.caption("붉은색은 기대 등급을 높인 기여, 푸른색은 낮춘 기여입니다. 비교 기준은 같은 길이의 무음입니다.")
        if not result.get("converged", True):
            st.warning("이 곡에서는 IG 기여도의 합과 모델 출력 변화 사이에 수치 오차가 남았습니다.")
    picks = top_intervals(importance, times, valid, duration=1, count=1)
    if picks:
        start, end = picks[0]
        duration = clip.valid_samples / clip.sample_rate
        end = min(end, duration)
        offset = clip.segment_start_sec
        st.write(f"**가장 강한 구간**　원곡 {offset + start:.1f}~{offset + end:.1f}초")
        left = max(0, int((start - 1) * clip.sample_rate))
        right = min(clip.valid_samples, int((end + 1) * clip.sample_rate))
        st.audio(audio_bytes(clip.waveform[left:right], clip.sample_rate))
        st.caption("선택 구간 앞뒤 1초를 함께 재생합니다.")
    elif method == "gradcam":
        st.info("이 구간에서는 양의 Grad-CAM 반응이 검출되지 않았습니다.")
    else:
        st.info("이 구간에서는 IG 기여가 0입니다.")
    st.plotly_chart(chart, width="stretch")


def _evidence(bundle, clip, prediction, state, artist_id):
    from ..stanine_inference import explain_clip

    st.subheader("모델의 판단 근거")
    st.caption(f"이 곡의 등급별 확률을 가중평균한 기대 등급 {prediction['expected_grade']:.2f}을 설명합니다.")
    method = st.radio("설명 방식", list(METHODS), format_func=METHODS.get,
                      horizontal=True, label_visibility="collapsed", key="stanine_method")
    methods = state["methods"]
    if method not in methods:
        with st.spinner(f"{METHODS[method]} 계산 중"):
            try:
                explanation = explain_clip(bundle, clip, [method], artist_id=artist_id)
                entry = explanation["methods"][method]
                methods[method] = {**entry, "cache_key": explanation.get("cache_key"),
                                   "options": explanation.get("options", {})}
                state["explanation"] = {
                    name: value for name, value in explanation.items()
                    if name not in {"methods", "cache_key", "options", "status"}
                }
                state.pop("report", None)
            except (OSError, ValueError, RuntimeError, ImportError) as exc:
                methods[method] = {"status": "failed", "error": str(exc)}
    result = methods[method]
    if result.get("status") != "completed":
        st.error(f"설명 계산에 실패했습니다. {result.get('error', '')}")
        if st.button("설명 다시 계산"):
            methods.pop(method)
            st.rerun()
    elif method == "group-shap":
        labels = [GROUP_LABELS.get(name, name) for name in result["feature_names"]]
        chart = feature_chart({**result, "feature_names": labels})
        chart.update_layout(xaxis_title="기대 등급")
        st.plotly_chart(chart, width="stretch")
        st.caption("오디오를 고정했을 때 각 특성이 기준 기대 등급에서 더하거나 뺀 값입니다.")
        if prediction.get("neighbors"):
            st.caption("유사곡 통계는 처음 검색한 이웃을 유지한 채 하나의 입력 그룹으로 설명합니다.")
    else:
        _sound_evidence(bundle, clip, method, result)


def main(bundle_path=None):
    st.set_page_config(page_title="음원 인기 예측 · FMA", page_icon="🎧", layout="centered",
                       initial_sidebar_state="collapsed")
    st.title("음원 인기 예측")
    if bundle_path is None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
        bundle_path = parser.parse_known_args()[0].bundle
    grade_path = Path(bundle_path)
    target = st.radio("예측 모델", ["grade", "count"], horizontal=True, key="prediction_target",
                      format_func={"grade": "인기 등급 (1~9등급)", "count": "누적 재생 수 (회)"}.get,
                      captions=["s42-audio" if grade_path == DEFAULT_BUNDLE else "사용자 지정 등급 모델",
                                "fusion-s42"])
    grade = target == "grade"
    if grade:
        path = grade_path
    else:
        try:
            count_settings = count_app.load_settings("configs/improve-performance/gui.toml")
        except (OSError, ValueError) as exc:
            st.error(f"재생 수 모델 설정을 읽을 수 없습니다. {exc}")
            return
        path = Path("models/fma/fusion-s42")
    name = "등급" if grade else "재생 수"
    manifest = path / "bundle.json"
    if not manifest.is_file():
        st.info(f"{name} 예측 모델을 찾을 수 없습니다. 지정된 경로는 {path}입니다.")
        st.caption("저장소에 포함된 대표 모델 폴더를 확인하세요.")
        return
    import torch

    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    device = st.sidebar.selectbox("계산 장치", devices, format_func=lambda d: "GPU (CUDA)" if d == "cuda" else "CPU")
    try:
        digest = file_hash(manifest)
        with st.spinner(f"{name} 모델을 불러오는 중"):
            loader = _load_bundle if grade else count_app._bundle
            bundle = loader(str(path.resolve()), device, digest)
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        st.error(f"{name} 모델을 불러올 수 없습니다. {exc}")
        return
    limit = settings(bundle.preprocess)
    with st.sidebar:
        st.caption(f"사용 모델 · {bundle.model_id}")
    if bundle.model_id.startswith("preview-"):
        st.info(f"학습 중 미리보기 모델을 사용하고 있습니다. ({bundle.model_id})")
    upload = st.file_uploader("분석할 음원", type=["mp3", "wav", "flac"], key="analysis_upload",
                              max_upload_size=ceil(limit["max_upload_bytes"] / 1024**2))
    st.caption(f"MP3 · WAV · FLAC　|　{limit['min_duration_sec']:g}초~{limit['max_duration_sec']/60:g}분　|　"
               f"최대 {limit['max_upload_bytes']/(1024**2):g} MiB")
    if upload is None:
        st.session_state.pop("stanine_analysis", None)
        count_app._reset_for_input(None)
        return
    if upload.size > limit["max_upload_bytes"]:
        st.error("모델의 업로드 크기 한도를 넘었습니다.")
        return
    source = upload.getvalue()
    with st.expander("분석 설정"):
        genres = ["unknown", *[name for name, index in bundle.genre_vocab.items() if index != 0]]
        genre = st.selectbox("장르", genres, format_func=lambda x: "모름" if x == "unknown" else x)
        center = st.checkbox("곡 중앙의 30초 분석", value=True)
        start = None if center else st.number_input("분석 시작 위치 (초)", min_value=0.0, step=1.0)
        artist_id = None
        if grade and bundle.config["variant"] == "neighbors":
            artist_id = st.number_input("FMA 아티스트 ID (선택)", min_value=1, step=1, value=None,
                                        help="같은 아티스트의 곡을 유사곡 검색에서 제외합니다.")
    source_hash = sha256(source).hexdigest()
    title = Path(upload.name).stem
    if not grade:
        count_app.render_count_analysis(bundle, count_settings, source, source_hash, start, genre, None, title)
        return
    from ..stanine_inference import predict_clip, prepare_clip

    key = (source_hash, genre, start, artist_id, digest, device)
    count_app._reset_for_input(key)
    count_app._collect_job()
    state = st.session_state.get("stanine_analysis")
    if state is None or state["key"] != key:
        st.session_state.pop("stanine_method", None)
        with st.spinner("음원에서 특징을 추출하고 등급을 예측하는 중"):
            try:
                clip = prepare_clip(source, bundle, segment_start=start, genre=genre)
                prediction = predict_clip(bundle, clip, artist_id=artist_id)
            except (OSError, ValueError, RuntimeError) as exc:
                st.session_state.pop("stanine_analysis", None)
                st.error(f"음원을 분석할 수 없습니다. {exc}")
                return
        state = {"key": key, "clip": clip, "prediction": prediction, "methods": {}}
        st.session_state["stanine_analysis"] = state
    clip, prediction = state["clip"], state["prediction"]
    _grade_card(title, prediction)
    if "job" in st.session_state:
        count_app._job_progress()
    if bundle.config["variant"] == "audio":
        count_app.editor.panel(bundle, source, clip, {"methods": state["methods"]}, prediction=prediction)
    end = clip.segment_start_sec + clip.valid_samples / clip.sample_rate
    st.caption(f"분석한 음원 · 원곡 {clip.segment_start_sec:.1f}~{end:.1f}초")
    st.audio(audio_bytes(clip.waveform[:clip.valid_samples], clip.sample_rate))
    neighbors = prediction.get("neighbors")
    if neighbors:
        with st.expander("모델이 참고한 유사곡"):
            pool = "전체 장르" if neighbors["fallback"] else "같은 장르"
            st.write(f"{pool}에서 찾은 유사곡 **{neighbors['n_neighbors']}곡**의 "
                     f"절사평균은 **{neighbors['trimmed_mean']:,.0f}회**입니다.")
    _evidence(bundle, clip, prediction, state, artist_id)
    if state.get("explanation"):
        from ..inference.export import export_report

        if st.button("분석 보고서 만들기"):
            with st.spinner("확인한 설명을 보고서로 묶는 중"):
                complete = all(entry.get("status") == "completed" for entry in state["methods"].values())
                explanation = {**state["explanation"], "methods": state["methods"],
                               "status": "completed" if complete else "partial"}
                state["report"] = export_report(prediction, explanation, comparison=st.session_state.get("edit_report"))
        if "report" in state:
            st.download_button("분석 보고서 다운로드", state["report"], "fma-stanine-analysis.zip",
                               mime="application/zip")
