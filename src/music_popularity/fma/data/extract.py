import importlib.metadata
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..common import artifact_path, file_hash, load_config, load_json, object_hash, write_json
from ..preprocessing import extract_acoustic
from ..preprocessing.audio import decode_audio
from ..preprocessing.mel import frame_mask, log_mel
from ..preprocessing.schema import feature_schema, settings


def _atomic_npz(path, **values):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as output:
        np.savez_compressed(output, **values)
    temporary.replace(path)


def _extract_track(row, config, work, cache):
    if file_hash(row.audio_path) != row.source_hash:
        raise ValueError(f"원본 음원이 변경되었습니다: {row.track_id}")
    temp = work / f"{row.track_id}.npz"
    reused = temp.exists()
    if reused:
        with np.load(temp, allow_pickle=False) as item:
            raw, mel, mask = item["raw"], item["mel"], item["valid_frame_mask"]
    else:
        waveform, valid, _, _, _ = decode_audio(row.audio_path, config, segment_start=0)
        raw = extract_acoustic(waveform, valid, config)
        mel, mask = log_mel(waveform, config), frame_mask(valid)
        _atomic_npz(temp, raw=raw, mel=mel, valid_frame_mask=mask)
    if (mel.shape != (128, 1292) or raw.shape != (148,) or not np.isfinite(raw).all()
            or not np.isfinite(mel).all() or mask.shape != (1292,) or mask.dtype != bool
            or not mask.any() or not np.array_equal(mask, frame_mask(row.valid_samples))):
        raise ValueError(f"특성 캐시 손상: {row.track_id}")
    _atomic_npz(cache / f"{row.track_id}.npz", mel=mel, valid_frame_mask=mask)
    if row.split == "training":
        active = mel[:, mask].astype(np.float64)
        return raw, active.sum(axis=1), (active ** 2).sum(axis=1), active.shape[1], reused
    return raw, None, None, 0, reused


def _ordered_tracks(rows, config, work, cache, workers):
    """Warm lazy audio imports once; bound submitted tasks and preserve row order."""
    rows = iter(rows)
    # A cached first row does not initialize librosa's lazy DSP modules. On a
    # resumed run, keep consuming cached rows until one fresh extraction warms
    # them on this thread before submitting concurrent DSP work.
    for first in rows:
        result = _extract_track(first, config, work, cache)
        yield result
        if not result[-1]:
            break
    else:
        return
    if workers == 1:
        for row in rows:
            yield _extract_track(row, config, work, cache)
        return
    with ThreadPoolExecutor(max_workers=workers) as executor:
        pending = deque()
        for _ in range(workers * 2):
            row = next(rows, None)
            if row is None:
                break
            pending.append(executor.submit(_extract_track, row, config, work, cache))
        while pending:
            yield pending.popleft().result()
            row = next(rows, None)
            if row is not None:
                pending.append(executor.submit(_extract_track, row, config, work, cache))


def extract(dataset, config, workers=1):
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers는 양의 정수여야 합니다.")
    directory = artifact_path("data/processed", dataset)
    c = settings(load_config(config))
    schema = feature_schema(c)
    versions = {name: importlib.metadata.version(name) for name in ("librosa", "numpy", "soundfile", "soxr")}
    source_dir = Path(__file__).parent.parent / "preprocessing"
    source_hashes = {path.name: file_hash(path) for path in sorted(source_dir.glob("*.py"))}
    source_hashes["data/extract.py"] = file_hash(__file__)
    fingerprint = object_hash({"config": c, "schema": schema["hash"], "versions": versions,
                               "extractor_code_hashes": source_hashes,
                               "manifest": file_hash(directory / "manifest.parquet")})
    marker = directory / "features-complete.json"
    if marker.exists():
        previous = load_json(marker)
        if previous["fingerprint"] != fingerprint:
            raise ValueError("완료된 특성과 설정이 다릅니다. 새 dataset ID를 사용하세요.")
        for name, checksum in previous["files"].items():
            if file_hash(directory / name) != checksum:
                raise ValueError(f"완료된 특성 파일 hash가 다릅니다: {name}")
        print(f"{directory}: 검증된 특성 재사용")
        return directory
    frame = pd.read_parquet(directory / "manifest.parquet")
    if frame.empty or frame.track_id.duplicated().any():
        raise ValueError("manifest에는 중복 없는 track_id가 한 개 이상 필요합니다.")
    cache = directory / "mel-cache"
    cache.mkdir(exist_ok=True)
    work = directory / "feature-work" / fingerprint
    work.mkdir(parents=True, exist_ok=True)
    all_numeric, mel_sum, mel_sq, mel_count = [], np.zeros(128), np.zeros(128), 0
    started = time.perf_counter()
    reused_count = 0
    results = _ordered_tracks(frame.itertuples(index=False), c, work, cache, workers)
    for completed, (raw, total, square, count, reused) in enumerate(results, 1):
        all_numeric.append(raw)
        reused_count += int(reused)
        if count:
            mel_sum += total
            mel_sq += square
            mel_count += count
        if completed == 1 or completed % 50 == 0 or completed == len(frame):
            print(f"extract {completed}/{len(frame)} · {time.perf_counter() - started:.1f}초 · workers={workers}", flush=True)
    numeric = np.stack(all_numeric)
    train = numeric[frame.split.to_numpy() == "training"]
    median = np.nanmedian(np.where(np.isfinite(train), train, np.nan), axis=0)
    if not np.isfinite(median).all() or mel_count == 0:
        raise ValueError("학습 통계를 계산할 수 없습니다.")
    train = np.where(np.isfinite(train), train, median)
    mean_mel = mel_sum / mel_count
    stats = dict(numeric_median=median, numeric_mean=train.mean(axis=0),
                 numeric_std=np.maximum(train.std(axis=0), 1e-6), mel_mean=mean_mel.astype(np.float32),
                 mel_std=np.maximum(np.sqrt(np.maximum(mel_sq / mel_count - mean_mel ** 2, 0)), 1e-6).astype(np.float32))
    acoustic = pd.DataFrame(numeric, index=pd.Index(frame.track_id, name="track_id"), columns=schema["names"])
    acoustic.to_parquet(directory / "acoustic.parquet")
    _atomic_npz(directory / "stats.npz", **stats)
    genres = sorted(set(frame.loc[frame.split == "training", "genre"]) - {"unknown", "UNK"})
    write_json(directory / "genre_vocab.json", {"UNK": 0, **{name: index + 1 for index, name in enumerate(genres)}})
    write_json(directory / "feature_schema.json", schema)
    write_json(directory / "preprocess.json", {**c, "schema_version": 1, "feature_hash": schema["hash"], "extractor_versions": versions,
                                               "extractor_code_hashes": source_hashes})
    required = ["acoustic.parquet", "stats.npz", "genre_vocab.json", "feature_schema.json", "preprocess.json"]
    required += [f"mel-cache/{tid}.npz" for tid in frame.track_id]
    write_json(marker, {"fingerprint": fingerprint, "rows": len(frame), "seconds": time.perf_counter() - started,
                        "workers": workers, "cache_reused": reused_count, "newly_extracted": len(frame) - reused_count,
                        "files": {name: file_hash(directory / name) for name in required}})
    print(f"{directory}: T148·Mel {len(frame)}곡, {time.perf_counter() - started:.1f}초")
    return directory
