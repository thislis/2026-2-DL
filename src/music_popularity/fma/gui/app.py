"""Local FMA audio inference UI. Start with apps/fma_gui.py."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time
import tomllib

import numpy as np
import streamlit as st

from ..advice import build_advice
from ..inference.bundle import file_hash, json_value, load_bundle
from ..inference.export import export_report
from ..inference.intervals import load_interval_profile, prediction_interval
from ..inference.service import explain_clip, explanation_key, predict_clip, prepare_clip
from .jobs import submit
from .presentation import catalog, estimate_card, listening_section, reference_counts
from .views import audio_bytes, axes, cam_overlay, feature_chart, heatmap, top_intervals


@st.cache_resource(max_entries=3)
def _bundle(path, device, manifest_hash):
    return load_bundle(path, device)


def load_settings(path):
    with Path(path).open("rb") as source:
        settings = tomllib.load(source)
    # Older GUI configs also registered the experiment dashboard.
    settings.pop("experiment_dir", None)
    settings.pop("example_results", None)
    allowed = {"bundles", "device", "manifest", "max_upload_mib", "job_timeout_seconds", "track_catalog", "interval_profile"}
    unknown = set(settings) - allowed
    if unknown:
        raise ValueError(f"알 수 없는 GUI 설정: {sorted(unknown)}")
    if not isinstance(settings.get("bundles", []), list):
        raise ValueError("bundles는 모델 묶음 경로 목록이어야 합니다.")
    for key, default in (("max_upload_mib", 100), ("job_timeout_seconds", 600)):
        value = settings.get(key, default)
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{key}는 양수여야 합니다.")
        settings[key] = value
    return settings


def _reset_for_input(key):
    if st.session_state.get("input_key") == key:
        return
    previous = st.session_state.get("job")
    if previous:
        previous.cancel()
    for name in ("clip", "prediction", "explanations", "report", "job", "job_kind", "last_error"):
        st.session_state.pop(name, None)
    st.session_state["input_key"] = key


def _collect_job():
    job = st.session_state.get("job")
    if not job:
        return
    snapshot = job.snapshot()
    if snapshot["state"] not in {"completed", "partial", "cancelled", "failed"}:
        return
    if snapshot["state"] in {"completed", "partial"} and job.request_key == st.session_state.get("input_key"):
        result = job.result
        if st.session_state.get("job_kind") == "predict":
            st.session_state["clip"] = result["clip"]
            st.session_state["prediction"] = result["prediction"]
            if result.get("explanations"):
                st.session_state["explanations"] = result["explanations"]
        else:
            previous = st.session_state.get("explanations", {})
            merged = {**previous.get("methods", {}), **result["methods"]}
            st.session_state["explanations"] = {**result, "methods": merged}
            cache = st.session_state.setdefault("explanation_cache", {})
            cache[result["cache_key"]] = (time.monotonic(), result)
            while len(cache) > 8:
                cache.pop(next(iter(cache)))
        st.session_state.pop("report", None)
    elif snapshot["state"] == "failed":
        st.session_state["last_error"] = snapshot["error"]
    elif snapshot["state"] == "cancelled":
        st.session_state["last_error"] = "작업이 취소되었습니다. 기존 예측은 유지됩니다."
    st.session_state.pop("job", None)


@st.fragment(run_every=1)
def _job_progress():
    job = st.session_state.get("job")
    if not job:
        return
    snapshot = job.snapshot()
    st.info(f"{snapshot['message']} · {snapshot['elapsed']:.1f}초")
    st.caption("취소와 시간 제한은 처리 단계·설명 방법 경계에서 반영됩니다.")
    if st.button("작업 취소", key="cancel_job"):
        job.cancel()
    if snapshot["state"] in {"completed", "partial", "cancelled", "failed"}:
        st.rerun(scope="app")


def _audio_source(settings):
    manifest_path = settings.get("manifest")
    choices = ["내 음원 업로드"]
    if manifest_path and Path(manifest_path).is_file():
        choices.insert(0, "평가곡 선택")
    mode = st.radio("입력 방식", choices, horizontal=True)
    truth = None
    fixed_genre = None
    if mode == "평가곡 선택":
        import pandas as pd
        frame = pd.read_parquet(manifest_path)
        required = {"track_id", "audio_path", "split", "genre"}
        if not required.issubset(frame.columns):
            st.error("평가곡 manifest에 track_id/audio_path/split/genre가 필요합니다.")
            return None
        frame = frame.loc[frame["split"].isin(["validation", "test"])].copy()
        if frame.empty:
            st.info("조회할 validation/test 곡이 없습니다.")
            return None
        names = {}
        path = Path(settings.get("track_catalog", ""))
        if path.is_file():
            names = catalog(str(path), path.stat().st_mtime_ns)
        def song_name(tid):
            return names.get(tid) or f"FMA 트랙 {tid}"
        selected = st.selectbox("평가곡", frame["track_id"].tolist(), format_func=song_name)
        row = frame.loc[frame.track_id == selected].iloc[0]
        source = Path(row.audio_path)
        if not source.is_file():
            st.error(f"평가곡 오디오 파일을 찾지 못했습니다: {source}")
            return None
        source_key = file_hash(source)
        fixed_genre = str(row.genre)
        if "log_listens" in row and np.isfinite(row.log_listens):
            truth = float(row.log_listens)
        st.caption("FMA 제공 클립은 시작부터 분석합니다.")
        return source, source_key, 0.0, fixed_genre, truth, song_name(selected)
    upload = st.file_uploader("MP3 · WAV · FLAC 음원", type=["mp3", "wav", "flac"])
    st.caption(f"29초 이상, 최대 10분·{settings['max_upload_mib']:g} MiB. 긴 곡은 선택한 30초 클립만 분석합니다.")
    if upload is None:
        return None
    if upload.size > settings["max_upload_mib"] * 1024 ** 2:
        st.error("업로드 크기 제한을 넘었습니다.")
        return None
    source = upload.getvalue()
    st.audio(source)
    use_centre = st.checkbox("중앙 30초 자동 선택", value=True)
    segment = None if use_centre else st.number_input("분석 시작 위치 (초)", min_value=0.0, value=0.0, step=1.0)
    return source, sha256(source).hexdigest(), segment, fixed_genre, truth, Path(upload.name).stem


DIMENSION_ICONS = {"harmony": "🎼", "timbre": "🎛️", "brightness": "✨",
                   "dynamics": "🔊", "genre": "🏷️"}


def _render_advice_card(bundle, explanations):
    advice = build_advice(explanations)
    if advice is None:
        if "group-shap" in bundle.methods:
            st.info("곡별 조언 카드는 아래 '추가 설명 계산'에서 group-shap을 실행하면 표시됩니다.")
        return
    st.subheader("이 곡, 어떻게 손볼까?")
    st.caption("group-shap 기여 기반 · 모델의 입력 반응 설명이며 음악 수정의 인과 효과는 아닙니다")
    st.markdown(f"**{advice['summary']}**")
    for entry in advice["dimensions"]:
        raises = entry["direction"] == "raises"
        accent, badge = ("#3fae7a", "● 유지") if raises else ("#e08a2e", "● 변경")
        with st.container(border=True):
            st.markdown(
                f"<span style='color:{accent};font-weight:700;'>{badge}</span>"
                f"<span style='opacity:.7;'>　{DIMENSION_ICONS.get(entry['dimension'], '🎵')} {entry['label']}</span>",
                unsafe_allow_html=True)
            st.markdown(
                f"<p style='font-size:1.3rem;font-weight:700;line-height:1.5;margin:.3rem 0 .45rem 0;'>"
                f"{entry['action']}</p>",
                unsafe_allow_html=True)
            st.markdown(
                f"기여도 <span style='color:{accent};font-weight:600;'>{entry['contribution']:+.3f}</span> "
                f"log_listens · 전체 기여 중 {entry['share']:.0%}",
                unsafe_allow_html=True)
    st.caption(advice["notes"])


def _render_results(bundle, truth, title, settings):
    clip = st.session_state.get("clip")
    prediction = st.session_state.get("prediction")
    if clip is None or prediction is None:
        return
    reference = None
    path = Path(settings.get("manifest", ""))
    digest = bundle.metadata.get("dataset_sha256")
    if path.is_file() and digest and bundle.metadata.get("data_provenance", {}).get("source") == "FMA Medium":
        reference = reference_counts(str(path), path.stat().st_mtime_ns, digest)
    estimate_card(title, prediction.get("predicted_listens_inverse"), reference,
                  np.expm1(truth) if truth is not None else None,
                  clip.genre if clip.genre_id else None, interval=prediction.get("prediction_interval"))
    _render_advice_card(bundle, st.session_state.get("explanations"))
    st.audio(audio_bytes(clip.waveform[:clip.valid_samples], clip.sample_rate))
    results = st.session_state.get("explanations", {}).get("methods", {})
    cam = results.get("gradcam", {})
    if cam.get("status") == "completed":
        listening_section(clip, cam, bundle.preprocess.get("hop_length", 512))
    with st.expander("예측 근거 자세히 보기"):
        _render_details(bundle, clip, prediction, results)


def _render_details(bundle, clip, prediction, results):
    tabs = st.tabs(["소리의 분포", "음향 특성 SHAP", "Grad-CAM", "Integrated Gradients", "검증·기록"])
    times, frequencies = axes(bundle, clip)
    valid = np.asarray(clip.valid_frame_mask, dtype=bool)
    raw_mel = np.asarray(clip.mel[0]) * bundle.stats["mel_std"][:, None] + bundle.stats["mel_mean"][:, None]
    with tabs[0]:
        figure = heatmap(raw_mel[:, valid], times[valid], frequencies, "원본 log-Mel")
        figure.data[0].zmin = None
        figure.data[0].colorbar.title.text = "ln power"
        st.plotly_chart(figure, width="stretch")
        with st.expander("모델 카드"):
            st.markdown((bundle.path / "model_card.md").read_text(encoding="utf-8"))
    with tabs[1]:
        method = "tree-shap" if "tree-shap" in bundle.methods else "group-shap"
        result = results.get(method)
        if method not in bundle.methods:
            st.info("이 모델에는 정형 SHAP 설명이 없습니다.")
        elif not result:
            st.info("설명 계산에서 SHAP을 선택하세요.")
        elif result.get("status") != "completed":
            st.error(result.get("error", "SHAP 계산 실패"))
        else:
            st.caption(result.get("scope", "선택 모델의 로그 출력 기여도"))
            st.plotly_chart(feature_chart(result), width="stretch")
            st.write({key: json_value(result.get(key)) for key in ("base_value", "output_value", "attribution_sum", "delta", "converged")})
    for tab, method in ((tabs[2], "gradcam"), (tabs[3], "ig")):
        with tab:
            result = results.get(method)
            if method not in bundle.methods:
                st.info("이 모델은 오디오 CNN 설명을 지원하지 않습니다.")
                continue
            if not result:
                st.info(f"설명 계산에서 {method}를 선택하세요.")
                continue
            if result.get("status") != "completed":
                st.error(result.get("error", "설명 계산 실패"))
                continue
            values = np.asarray(result["values"])
            signed = method == "ig"
            if signed and st.radio("IG 표시", ["양·음 기여", "절댓값"], horizontal=True) == "절댓값":
                values, signed = np.abs(values), False
            if method == "gradcam":
                opacity = st.slider("Grad-CAM 불투명도", min_value=0.0, max_value=1.0, value=.65, step=.05)
                chart = cam_overlay(raw_mel[:, valid], values[:, valid], times[valid], frequencies, opacity)
                if "raw_values" in result:
                    st.caption(f"hook 원래 해상도: {list(np.asarray(result['raw_values']).shape)} · 보간 지도는 더 정밀한 독립 설명을 뜻하지 않습니다.")
            else:
                chart = heatmap(values[:, valid], times[valid], frequencies, method, signed=signed)
            st.plotly_chart(chart, width="stretch")
            st.caption(result.get("scope", "선택 모델의 오디오 표현 설명"))
            if method == "ig":
                if not result.get("converged", False):
                    st.warning("IG 수치 수렴 검사를 통과하지 못했습니다. steps를 늘려 다시 계산할 수 있습니다.")
                st.write({key: json_value(result.get(key)) for key in ("baseline", "delta", "converged", "steps")})
            elif not np.any(values):
                st.info("양의 Grad-CAM이 모두 0입니다. 강조 구간을 임의로 만들지 않습니다.")
            importance = np.abs(np.asarray(result["values"])).sum(axis=0)
            import plotly.graph_objects as go
            st.plotly_chart(go.Figure(go.Scatter(x=times[valid], y=importance[valid], mode="lines"))
                            .update_layout(xaxis_title="클립 내부 시간 (초)", yaxis_title="절대 기여도 합", height=220), width="stretch")
            if method == "ig":
                frequency_importance = np.abs(np.asarray(result["values"]))[:, valid].sum(axis=1)
                st.plotly_chart(go.Figure(go.Scatter(x=frequencies, y=frequency_importance, mode="lines"))
                                .update_layout(xaxis_title="Mel 중심 주파수 (Hz)", yaxis_title="시간 방향 절대 IG 합", height=220), width="stretch")
            intervals = top_intervals(importance, times, valid)
            if intervals:
                interval = st.selectbox("중요 구간 듣기", intervals,
                                        format_func=lambda bounds: f"클립 {bounds[0]:.1f}–{bounds[1]:.1f}초", key=f"listen_{method}")
                start, end = (int(second * clip.sample_rate) for second in interval)
                st.audio(audio_bytes(clip.waveform[start:min(end, clip.valid_samples)], clip.sample_rate))
    with tabs[4]:
        st.caption("모델 출력과 입력 품질을 확인할 수 있습니다.")
        st.json(json_value(clip.qa))
        st.json(json_value(prediction))
        for name, result in results.items():
            with st.expander(f"{name} 검증·설정"):
                st.json(json_value({key: value for key, value in result.items() if not isinstance(value, np.ndarray)}))
    if st.button("보고서 만들기", disabled="job" in st.session_state):
        with st.spinner("그림과 결과를 묶는 중"):
            st.session_state["report"] = export_report(prediction, st.session_state.get("explanations"))
    if "report" in st.session_state:
        st.download_button("분석 보고서 ZIP 다운로드", st.session_state["report"], file_name="fma-analysis.zip", mime="application/zip")


def main(config_path=None):
    st.set_page_config(page_title="FMA 음악 예측·설명", page_icon="🎵", layout="wide")
    if config_path is None:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", default="configs/fma/gui.toml")
        config_path = parser.parse_known_args()[0].config
    try:
        settings = load_settings(config_path)
    except (OSError, ValueError) as exc:
        st.error(f"GUI 설정을 읽지 못했습니다: {exc}")
        return
    paths = [str(Path(path)) for path in settings.get("bundles", []) if (Path(path) / "bundle.json").is_file()]
    st.title("이 곡은 얼마나 재생될까?")
    if not paths:
        st.info("등록된 모델 묶음이 없습니다. 먼저 FMA 모델을 학습·export한 뒤 configs/fma/gui.toml의 bundles에 경로를 추가하세요.")
        st.code('uv run python -m music_popularity fma export --run fma-fusion-s42 --output runs/fma-fusion-s42/bundle')
        st.markdown("실행 절차: `docs/next-version/fma-run-guide.md`")
        return
    model_path = st.sidebar.selectbox("분석 모델 묶음", paths)
    device = st.sidebar.selectbox("계산 장치", ["cpu", "cuda"], index=1 if settings.get("device") == "cuda" else 0)
    try:
        bundle = _bundle(model_path, device, file_hash(Path(model_path) / "bundle.json"))
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        st.error(f"모델을 불러오지 못했습니다: {exc}")
        return
    st.sidebar.caption(f"모델: {bundle.kind} · 실제 장치: {bundle.device}")
    if bundle.metadata.get("data_provenance", {}).get("source") == "synthetic":
        st.warning("합성 음원으로 학습한 개발 데모입니다. 표시되는 예측·오차는 FMA 성능이나 실제 음악 인기도를 뜻하지 않습니다.")
    with st.sidebar:
        source_info = _audio_source(settings)
    if source_info is None:
        _reset_for_input(None)
        st.info("왼쪽에서 곡을 고르거나 음원을 올리면 예상 재생 수를 확인할 수 있습니다.")
        return
    source, source_hash, segment, fixed_genre, truth, title = source_info
    genres = ["unknown"] + [name for name, index in bundle.genre_vocab.items() if index != 0]
    index = genres.index(fixed_genre) if fixed_genre in genres else 0
    genre = st.sidebar.selectbox("장르", genres, index=index,
                         format_func=lambda name: "모름" if name == "unknown" else name,
                         key=f"genre_{source_hash}")
    render_count_analysis(bundle, settings, source, source_hash, segment, genre, truth, title)


def render_count_analysis(bundle, settings, source, source_hash, segment, genre, truth, title):
    """Show the regression model's prediction and explanations for the selected clip."""
    device = bundle.device
    interval_profile = None
    if settings.get("interval_profile"):
        try:
            interval_profile = load_interval_profile(settings["interval_profile"], bundle.manifest)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            st.warning(f"예측 범위를 불러올 수 없어 점예측만 표시합니다. {exc}")
    request_key = sha256(json.dumps([bundle.manifest, source_hash, segment, genre, device, interval_profile], sort_keys=True).encode()).hexdigest()
    changed = st.session_state.get("input_key") != request_key
    _reset_for_input(request_key)
    _collect_job()
    if st.session_state.get("last_error"):
        st.error(st.session_state["last_error"])
    busy = "job" in st.session_state
    retry = bool(st.session_state.get("last_error")) and st.button("다시 분석")
    if not busy and (changed or retry):
        def predict_job(job):
            job.checkpoint("preprocessing", "음원 검증·Mel·T148 추출 중")
            clip = prepare_clip(source, bundle, segment_start=segment, genre=genre)
            job.checkpoint("predicting", "인기도 예측 중")
            result = {"clip": clip, "prediction": predict_clip(bundle, clip)}
            if interval_profile:
                prediction = result["prediction"]
                prediction["prediction_interval"] = prediction_interval(
                    interval_profile, prediction["predicted_log_listens"], clip.genre_id)
            if "gradcam" in bundle.methods:
                job.checkpoint("explaining", "모델이 주목한 구간을 찾는 중")
                result["explanations"] = explain_clip(bundle, clip, ["gradcam"], {})
            return result
        st.session_state["job"] = submit(request_key, predict_job, settings["job_timeout_seconds"])
        st.session_state["job_kind"] = "predict"
        st.session_state.pop("last_error", None)
        st.rerun()
    if "job" in st.session_state:
        _job_progress()
    _render_results(bundle, truth, title, settings)
    if st.session_state.get("prediction"):
        with st.expander("추가 설명 계산 · SHAP / Integrated Gradients"):
            methods = st.multiselect("계산할 설명", bundle.methods, default=bundle.methods)
            columns = st.columns(3)
            baseline = columns[0].selectbox("IG 기준 표현", ["silence", "train_mean"], format_func=lambda value: "전처리한 무음" if value == "silence" else "train 평균 표현")
            steps = columns[1].selectbox("IG 적분 steps", [64, 128, 256])
            permutations = columns[2].selectbox("그룹 Shapley 순열 수", [8, 16, 32, 64], index=2)
            options = {"baseline": baseline, "ig_steps": steps, "ig_max_steps": max(256, steps), "permutations": permutations}
            if st.button("설명 계산", disabled=busy or not methods):
                clip = st.session_state["clip"]
                key = explanation_key(bundle, clip, methods, {**options, "device": bundle.device, "include_genre": bundle.config.get("include_genre", True)})
                cached = st.session_state.get("explanation_cache", {}).get(key)
                if cached and time.monotonic() - cached[0] < 3600:
                    previous = st.session_state.get("explanations", {}).get("methods", {})
                    st.session_state["explanations"] = {
                        **cached[1], "methods": {**previous, **cached[1]["methods"]},
                    }
                    st.session_state.pop("report", None)
                else:
                    def explanation_job(job):
                        combined = None
                        for method in methods:
                            job.checkpoint("explaining", f"{method} 계산 중")
                            result = explain_clip(bundle, clip, [method], options)
                            if combined is None:
                                combined = result
                            else:
                                combined["methods"].update(result["methods"])
                        combined["cache_key"] = key
                        completed = sum(item.get("status") == "completed" for item in combined["methods"].values())
                        combined["status"] = "completed" if completed == len(combined["methods"]) else "partial"
                        return combined
                    st.session_state["job"] = submit(request_key, explanation_job, settings["job_timeout_seconds"])
                    st.session_state["job_kind"] = "explain"
                    st.session_state.pop("last_error", None)
                st.rerun()
