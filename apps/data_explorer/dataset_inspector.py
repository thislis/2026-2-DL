"""Explore the distribution and individual rows of one local music dataset."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from music_popularity.fma.imbalance_data import genre_iqr_outliers
from music_popularity.fma.preprocessing.schema import settings
from audio_inspector import inspect_audio


def dataset_files(root=Path("data")):
    raw, processed = root / "raw", root / "processed"
    files = {p.parent.name: (p,) for p in sorted(processed.glob("*/manifest.parquet"))}
    for train in sorted(processed.glob("*/train.csv")):
        holdout = train.with_name("holdout.csv")
        if holdout.is_file():
            files[train.parent.name] = (train, holdout)
    for path in sorted([*raw.glob("*.csv"), *raw.glob("*/*/tracks.csv")]):
        files[f"원본 · {path.relative_to(raw).as_posix()}"] = (path,)
    return files


def _raw_tracks(path):
    fields = {("set", "split"): "split", ("set", "subset"): "subset",
              ("track", "listens"): "listens", ("track", "genre_top"): "genre",
              ("track", "title"): "track_name", ("artist", "name"): "artist_name",
              ("track", "duration"): "actual_duration"}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        headers = list(zip(next(reader), next(reader)))
    positions = {0: "track_id", **{i: fields[pair] for i, pair in enumerate(headers) if pair in fields}}
    return pd.read_csv(path, skiprows=3, header=None, usecols=list(positions)).rename(columns=positions)


@st.cache_data(max_entries=3, show_spinner=False)
def _read_dataset(paths, timestamps):
    path = paths[0]
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if len(paths) == 2:
        return pd.concat([pd.read_csv(p).assign(split=p.stem) for p in paths], ignore_index=True)
    if path.name == "tracks.csv" and path.parent.name in {"metadata", "fma_metadata"}:
        return _raw_tracks(path)
    return pd.read_csv(path, low_memory=False)


def _audio_path(row, path):
    if path is None:
        return None
    if path.name == "manifest.parquet" and pd.notna(row.get("audio_path")):
        candidate = Path(row.audio_path)
        if candidate.suffix.lower() in {".mp3", ".wav", ".flac"} and candidate.is_file():
            return candidate
    if path.name == "tracks.csv" and path.parent.name in {"metadata", "fma_metadata"}:
        stem = str(row.track_id).zfill(6)
        for folder in ("fma_medium", "fma_large", "audio"):
            for ext in (".mp3", ".wav", ".flac"):
                candidate = path.parent.parent / folder / stem[:3] / (stem + ext)
                if candidate.is_file():
                    return candidate
    return None


def _inspect_rows(frame, dataset_key, path):
    if frame.empty:
        st.info("데이터셋에 행이 없습니다.")
        return
    metrics = [name for name in frame.select_dtypes(include="number")
               if not name.endswith("_id") and name != "index"]
    if not metrics:
        st.info("분포를 계산할 수치 열이 없습니다.")
        st.dataframe(frame.head(100), hide_index=True)
        return
    default = next((name for name in ("listens", "popularity") if name in metrics), metrics[0])
    column = st.selectbox("분석할 수치 열", metrics, index=metrics.index(default))
    genre_filter, split_filter = st.columns(2)
    selected = {}
    for name, label, container in (("genre", "장르", genre_filter), ("split", "분할", split_filter)):
        if name in frame:
            selected[name] = container.multiselect(label, sorted(frame[name].dropna().unique(), key=str),
                                                    placeholder="전체", key=f"{dataset_key}_{name}")
            if selected[name]:
                frame = frame.loc[frame[name].isin(selected[name])]
    if frame.empty:
        st.info("선택한 조건에 맞는 행이 없습니다.")
        return

    values = frame[column].to_numpy(dtype=float, na_value=np.nan).copy()
    values[~np.isfinite(values)] = np.nan
    use_log = column == "listens"
    if use_log:
        values[values < 0] = np.nan
    scores = np.log1p(values) if use_log else values
    groups = frame["genre"].astype("string").fillna("장르 미상") if "genre" in frame else pd.Series("전체", index=frame.index)
    reasons, fences = genre_iqr_outliers(groups.to_frame("genre"), scores)
    flagged = reasons != ""
    valid = np.isfinite(values)

    total, median, outliers = st.columns(3)
    total.metric("선택한 행", f"{len(frame):,}")
    median.metric(f"{column} 중앙값", f"{np.median(values[valid]):,.2f}" if valid.any() else "—")
    outliers.metric("이상치 후보", f"{flagged.sum():,}")
    if "genre" in frame:
        counts = groups.value_counts()
        st.bar_chart(counts.rename("행 수").rename_axis("장르"), sort=False)
    if valid.any():
        frequencies, edges = np.histogram(scores[valid], bins=40)
        axis_label = f"log1p({column})" if use_log else column
        chart = go.Figure(go.Bar(x=(edges[:-1] + edges[1:]) / 2, y=frequencies, width=np.diff(edges),
                                 marker_color="#197d72"))
        chart.update_layout(xaxis_title=axis_label, yaxis_title="행 수", height=270,
                            margin=dict(l=40, r=10, t=10, b=40), bargap=0)
        st.plotly_chart(chart, width="stretch")
    st.caption(f"분포와 이상치 계산에서 결측·유효하지 않은 값 {(~valid).sum():,}행을 제외했습니다.")

    st.subheader("곡 목록")
    only_outliers = st.toggle("이상치 후보만 보기", value=True)
    scale = "재생 수에 log1p를 적용한 뒤 " if use_log else ""
    st.caption(f"현재 필터의 유효한 행에서 {scale}장르별 1.5 × IQR 경계를 계산합니다. "
               "장르 열이 없으면 전체를 한 그룹으로 봅니다. 4행 미만이거나 IQR이 0인 그룹은 판정을 건너뜁니다.")
    rows = frame.iloc[np.flatnonzero(flagged)] if only_outliers else frame
    if rows.empty:
        st.info("이 조건에서 경계를 벗어난 곡이 없습니다.")
        return
    fields = list(dict.fromkeys(name for name in ("track_id", "track_name", "artist_name", "genre", "split", column)
                                if name in rows))
    table = rows[fields].copy()
    flags = reasons[flagged] if only_outliers else reasons
    table["판정"] = pd.Series(flags, index=rows.index).map({"outlier_lower": "하한 미만", "outlier_upper": "상한 초과", "": "—"})
    if only_outliers:
        bounds = fences.set_index("genre")[["lower", "upper"]].astype(float)
        if use_log:
            bounds = np.expm1(bounds)
        for key, label in (("lower", "하한"), ("upper", "상한")):
            table[label] = groups.loc[rows.index].map(bounds[key])
    selection_key = sha256(repr((dataset_key, column, selected, only_outliers)).encode()).hexdigest()
    event = st.dataframe(table, hide_index=True, on_select="rerun", selection_mode="single-row",
                         key=selection_key, width="stretch")
    if event.selection.rows:
        row = rows.iloc[event.selection.rows[0]]
        st.subheader("선택한 곡")
        st.dataframe(row.astype("string").rename("값").rename_axis("열"), width="stretch")
        try:
            audio_path = _audio_path(row, path)
            if audio_path is None:
                st.info("이 행에 연결된 로컬 음원 파일이 없습니다.")
            elif audio_path.stat().st_size > settings()["max_upload_bytes"]:
                st.info("음원 크기가 100 MiB를 초과합니다.")
            else:
                inspect_audio(audio_path.read_bytes())
        except OSError as exc:
            st.error(f"연결한 음원을 읽을 수 없습니다. {exc}")


def inspect_dataset():
    files = dataset_files()
    upload_label = "CSV 파일 열기"
    choices = [*files, upload_label]
    default = choices.index("fma-medium-v1") if "fma-medium-v1" in files else 0
    name = st.selectbox("데이터셋", choices, index=default)
    path = None
    try:
        if name == upload_label:
            upload = st.file_uploader("데이터 CSV", type=["csv"])
            if upload is None:
                return
            frame = pd.read_csv(upload, low_memory=False)
            dataset_key = upload.file_id
        else:
            paths = files[name]
            path = paths[0]
            timestamps = tuple(p.stat().st_mtime_ns for p in paths)
            frame = _read_dataset(paths, timestamps)
            dataset_key = str((name, timestamps))
    except (OSError, ValueError, StopIteration) as exc:
        st.error(f"데이터를 읽을 수 없습니다. {exc}")
        return
    _inspect_rows(frame, dataset_key, path)
