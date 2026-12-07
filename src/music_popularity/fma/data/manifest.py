import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import pandas as pd

from ..common import artifact_path, file_hash, load_config, new_directory, object_hash, validate_keys, write_json
from ..preprocessing.audio import decode_audio


def audit_feature_header(path):
    header = pd.read_csv(path, header=[0, 1, 2], index_col=0, nrows=0).columns
    if len(header) != 518 or header.duplicated().any():
        raise ValueError(f"공식 features.csv 헤더는 중복 없는 518열이어야 합니다: {len(header)}")
    if len(set(header.get_level_values(0))) != 11:
        raise ValueError("공식 features.csv의 11개 특성군을 확인할 수 없습니다.")
    expected = {"mean", "std", "skew", "kurtosis", "median", "min", "max"}
    if set(header.get_level_values(1)) != expected:
        raise ValueError("공식 features.csv 통계 이름이 예상 schema와 다릅니다.")
    sizes = dict(chroma_stft=12, chroma_cqt=12, chroma_cens=12, tonnetz=6,
                 mfcc=20, rmse=1, zcr=1, spectral_centroid=1,
                 spectral_bandwidth=1, spectral_contrast=7, spectral_rolloff=1)
    expected_columns = {(name, statistic, f"{index:02d}") for name, size in sizes.items()
                        for statistic in expected for index in range(1, size + 1)}
    if set(header.to_list()) != expected_columns:
        raise ValueError("공식 features.csv 특성군·통계·차원 번호가 예상 schema와 다릅니다.")
    return {"columns": len(header), "groups": sorted(set(header.get_level_values(0))),
            "header": [list(item) for item in header], "sha256": file_hash(path)}


def _known_id(value):
    return pd.notna(value) and str(value).strip().lower() not in {"", "0", "0.0", "-1", "-1.0", "unknown", "none", "nan"}


def _bounded_results(function, items, workers):
    """Preserve input order and keep at most 2 * workers tasks in flight.

    Complete the first successful decode on this thread so librosa's lazy
    imports and resampling initialization cannot race between worker threads.
    """
    items = iter(items)
    for item in items:
        result = function(item)
        yield result
        if result[0] is not None:
            break
    if workers == 1:
        for item in items:
            yield function(item)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque()
        for _ in range(workers * 2):
            try:
                pending.append(executor.submit(function, next(items)))
            except StopIteration:
                break
        while pending:
            yield pending.popleft().result()
            try:
                pending.append(executor.submit(function, next(items)))
            except StopIteration:
                pass


def prepare(config, dataset):
    started = time.perf_counter()
    c = load_config(config)
    validate_keys(c, {"metadata_dir", "audio_dir", "min_duration_sec", "max_tracks", "require_official_features", "source", "workers"}, "FMA 데이터")
    workers = c.get("workers", 1)
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 32:
        raise ValueError("workers는 1–32 사이 정수여야 합니다.")
    if c.get("source", "FMA Medium") not in {"FMA Medium", "synthetic"}:
        raise ValueError("데이터 source는 FMA Medium 또는 synthetic이어야 합니다.")
    meta, audio_root = Path(c["metadata_dir"]), Path(c["audio_dir"])
    tracks_path = meta / "tracks.csv"
    tracks = pd.read_csv(tracks_path, header=[0, 1], index_col=0)
    required = {("set", "subset"), ("set", "split"), ("track", "listens"), ("track", "genre_top"), ("artist", "id")}
    if not required.issubset(tracks.columns):
        raise ValueError(f"tracks.csv 필수 열 누락: {required - set(tracks.columns)}")
    if tracks.index.duplicated().any():
        raise ValueError("tracks.csv에 중복 track_id가 있습니다.")
    official = None
    features = meta / "features.csv"
    if features.exists():
        official = audit_feature_header(features)
    elif c.get("require_official_features", True):
        raise ValueError("실제 518열 헤더 검증에 필요한 features.csv가 없습니다.")
    medium = tracks.loc[tracks[("set", "subset")].isin(["small", "medium"])].sort_index()
    limit = int(c.get("max_tracks", 0))
    if limit < 0:
        raise ValueError("max_tracks는 0 이상이어야 합니다.")
    if limit:
        medium = medium.iloc[:limit]
    records, excluded = [], []
    def audit_track(item):
        track_id, row = item
        try:
            tid = int(track_id)
            if tid < 0 or str(track_id) not in {str(tid), f"{tid}.0"}:
                raise ValueError("유효하지 않은 track ID")
            listens = float(row[("track", "listens")])
            if not np.isfinite(listens) or listens < 0:
                raise ValueError("invalid_target")
            split = row[("set", "split")]
            if split not in {"training", "validation", "test"}:
                raise ValueError("invalid_split")
            stem = f"{tid:06d}"
            paths = [audio_root / stem[:3] / (stem + ext) for ext in (".mp3", ".wav", ".flac")]
            path = next((p for p in paths if p.is_file()), None)
            if path is None:
                raise ValueError("missing_audio")
            waveform, valid, _, source_hash, qa = decode_audio(path, {"min_duration_sec": c.get("min_duration_sec", 29)}, segment_start=0)
            genre = row[("track", "genre_top")]
            genre = "unknown" if pd.isna(genre) else str(genre)
            record = dict(track_id=tid, audio_path=str(path.resolve()), split=split, genre=genre,
                                artist_id=row[("artist", "id")], album_id=row.get(("album", "id"), np.nan),
                                listens=listens, log_listens=float(np.log1p(listens)), actual_duration=qa["source_duration_sec"],
                                valid_samples=valid, source_hash=source_hash,
                                source_sample_rate=qa["source_sample_rate"], rms=qa["rms"],
                                clipping_ratio=qa["clipping_ratio"], silence_ratio=qa["silence_ratio"],
                                audio_hash=hashlib.sha256(waveform.astype("<f4").tobytes()).hexdigest(),
                                license=str(row.get(("track", "license"), "unknown")))
            return record, None
        except (ValueError, OSError) as exc:
            return None, {"track_id": str(track_id), "reason": str(exc)}

    for count, (record, exclusion) in enumerate(_bounded_results(audit_track, medium.iterrows(), workers), 1):
        if record is not None:
            records.append(record)
        else:
            excluded.append(exclusion)
        if count == 1 or count % 500 == 0 or count == len(medium):
            elapsed = time.perf_counter() - started
            print(f"QA {count}/{len(medium)}: decoded={len(records)}, excluded={len(excluded)}, "
                  f"seconds={elapsed:.1f}, workers={workers}", flush=True)
    if not records:
        raise ValueError("품질 검사를 통과한 FMA 음원이 없습니다.")
    frame = pd.DataFrame(records)
    drop = {}
    for _, group in frame.groupby("audio_hash"):
        if len(group) > 1:
            ids = group.track_id.tolist() if group.split.nunique() > 1 else sorted(group.track_id)[1:]
            drop.update({tid: "duplicate_audio" for tid in ids})
    frame = frame[~frame.track_id.isin(drop)].copy()
    for column in ("artist_id", "album_id"):
        for _, group in frame.loc[frame[column].map(_known_id)].groupby(column):
            if group.split.nunique() > 1:
                drop.update({tid: f"cross_split_{column}" for tid in group.track_id})
    excluded.extend({"track_id": str(tid), "reason": reason} for tid, reason in drop.items())
    frame = frame[~frame.track_id.isin(drop)].sort_values("track_id").reset_index(drop=True)
    if frame.empty or not (frame.split == "training").any():
        raise ValueError("누출·중복 제거 후 학습 표본이 없습니다.")
    provenance = {"schema_version": 1, "dataset": dataset, "settings": c,
                  "source": c.get("source", "FMA Medium"), "tracks_sha256": file_hash(tracks_path),
                  "official_features": official, "cohort_hash": object_hash(frame[["track_id", "split", "audio_hash"]].to_dict("records")),
                  "pilot": bool(limit)}
    destination = artifact_path("data/processed", dataset)
    with new_directory(destination) as out:
        frame.to_parquet(out / "manifest.parquet", index=False)
        pd.DataFrame(excluded, columns=["track_id", "reason"]).to_csv(out / "exclusions.csv", index=False)
        write_json(out / "provenance.json", provenance)
        write_json(out / "qa.json", {"selected_before_qa": len(medium), "included": len(frame),
                                    "excluded": len(excluded), "split_counts": frame.split.value_counts().to_dict(),
                                    "split_genres": frame.groupby(["split", "genre"]).size().rename("n").reset_index().to_dict("records"),
                                    "seconds": time.perf_counter() - started, "workers": workers,
                                    "zero_listens": int((frame.listens == 0).sum())})
    print(f"{destination}: {len(frame)}곡, 제외 {len(excluded)}곡")
    return destination
