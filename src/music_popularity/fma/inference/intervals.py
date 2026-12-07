"""Artist-balanced log-residual prediction intervals for a particular model bundle."""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


def bundle_signature(manifest):
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


def artist_balanced_radius(absolute_errors, artists, coverage):
    """Hierarchical conformal quantile including a virtual unseen artist at infinity."""
    scores = np.asarray(absolute_errors, dtype=float)
    groups = np.asarray(artists)
    if scores.ndim != 1 or groups.shape != scores.shape or not len(scores):
        raise ValueError("보정 오차와 아티스트 배열을 확인하세요.")
    if not 0 < coverage < 1 or not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError("보정 오차 또는 목표 포함률이 유효하지 않습니다.")
    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    # Each real artist has mass 1/(K+1), split evenly across their tracks.
    order = np.argsort(scores)
    cumulative = np.cumsum(1.0 / sizes[inverse[order]])
    rank = np.searchsorted(cumulative, coverage * (len(sizes) + 1))
    if rank == len(scores):
        raise ValueError("이 목표 포함률에서 유한한 구간을 얻기에는 보정 아티스트가 부족합니다.")
    return float(scores[order[rank]])


def count_bounds(predicted_log, radius):
    center = np.asarray(predicted_log, dtype=float)
    if not np.isfinite(center).all() or not math.isfinite(radius) or radius < 0:
        raise ValueError("모델 예측 또는 보정 반경을 확인하세요.")
    with np.errstate(over="raise"):
        endpoints = np.maximum(0, np.expm1([center - radius, center + radius]))
    return np.floor(endpoints[0]), np.ceil(endpoints[1])


def load_interval_profile(path, manifest):
    profile = json.loads(Path(path).read_text(encoding="utf-8"))
    if profile["version"] != 1 or profile["bundle_signature"] != bundle_signature(manifest):
        raise ValueError("보정 프로필과 선택한 모델 번들이 일치하지 않습니다.")
    if not 0 < profile["target_coverage"] < 1:
        raise ValueError("프로필의 목표 포함률을 확인하세요.")
    for name in ("known_genre", "unknown_genre"):
        mode = profile["modes"][name]
        if not math.isfinite(mode["radius"]) or mode["radius"] < 0:
            raise ValueError("프로필의 보정 반경을 확인하세요.")
        evaluation = mode["evaluation"]
        if not (0 <= evaluation["coverage"] <= 1 and 0 <= evaluation["top_decile_coverage"] <= 1
                and isinstance(evaluation["tracks"], int) and evaluation["tracks"] > 0):
            raise ValueError("프로필의 실측 포함률을 확인하세요.")
    return profile


def prediction_interval(profile, predicted_log, genre_id):
    mode_name = "known_genre" if genre_id else "unknown_genre"
    mode = profile["modes"][mode_name]
    low, high = count_bounds(predicted_log, mode["radius"])
    return {"lower": int(low), "upper": int(high), "mode": mode_name,
            "target_coverage": profile["target_coverage"],
            "evaluation_coverage": mode["evaluation"]["coverage"],
            "top_decile_coverage": mode["evaluation"]["top_decile_coverage"],
            "evaluation_tracks": mode["evaluation"]["tracks"]}
