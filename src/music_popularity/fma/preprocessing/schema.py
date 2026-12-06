"""Versioned T148 schema; official CSV dimensions are audited separately."""

from ..common import object_hash, validate_keys

GROUPS = {
    "chroma_stft": 12, "chroma_cqt": 12, "chroma_cens": 12,
    "mfcc": 20, "tonnetz": 6, "spectral_contrast": 7, "rms": 1,
    "zero_crossing_rate": 1, "spectral_centroid": 1,
    "spectral_bandwidth": 1, "spectral_rolloff": 1,
}
DEFAULTS = dict(sample_rate=22050, duration_sec=30.0, min_duration_sec=29.0,
                max_duration_sec=600.0, max_upload_bytes=104857600,
                n_fft=2048, hop_length=512, n_mels=128, fmin=0.0,
                fmax=11025.0, log_floor=1e-10, res_type="soxr_hq")


def settings(config=None):
    config = dict(config or {})
    # Serialized metadata is not a user-tunable extraction option.
    for key in ("schema_version", "feature_hash", "extractor_versions", "extractor_code_hashes", "hash"):
        config.pop(key, None)
    validate_keys(config, DEFAULTS, "오디오 전처리")
    result = {**DEFAULTS, **config}
    fixed = ("sample_rate", "duration_sec", "n_fft", "hop_length", "n_mels", "fmin", "fmax")
    if any(result[k] != DEFAULTS[k] for k in fixed):
        raise ValueError("v1 오디오 해상도는 고정입니다. 변경하려면 새 schema 버전을 구현하세요.")
    if not 0 < result["log_floor"] < 1:
        raise ValueError("log_floor는 0과 1 사이여야 합니다.")
    if not 0 < result["min_duration_sec"] <= result["duration_sec"] <= result["max_duration_sec"]:
        raise ValueError("유효하지 않은 오디오 길이 설정입니다.")
    if result["max_upload_bytes"] <= 0 or result["res_type"] != "soxr_hq":
        raise ValueError("유효하지 않은 업로드 크기 또는 resampler입니다.")
    return result


def feature_schema(config=None):
    names, groups = [], {}
    for group, count in GROUPS.items():
        groups[group] = []
        for index in range(count):
            for statistic in ("mean", "std"):
                groups[group].append(len(names))
                names.append(f"{group}.{index:02d}.{statistic}")
    assert len(names) == 148
    result = {"version": 1, "name": "T148", "names": names, "groups": groups,
              "statistics": ["mean", "std"], "ddof": 0,
              "audio": settings(config), "frame_policy": "center_sample_lt_valid_samples",
              "parameters": {"mfcc": {"n_mfcc": 20, "dct_type": 2, "norm": "ortho", "lifter": 0,
                                          "db_ref": 1.0, "amin": 1e-10, "top_db": 80.0},
                             "cqt": {"fmin": 32.70319566257483, "n_bins": 84, "bins_per_octave": 12,
                                     "tuning": 0.0, "filter_scale": 1, "norm": 1, "sparsity": 0.01,
                                     "window": "hann", "scale": True, "pad_mode": "constant"},
                             "chroma": {"norm": "inf", "tuning": 0.0},
                             "cens": {"norm": 2, "win_len_smooth": 41, "smoothing_window": "hann"},
                             "tonnetz": {"input": "chroma_cqt", "harmonic_separation": False},
                             "contrast": {"fmin": 200, "n_bands": 6, "quantile": 0.02, "linear": False},
                             "rolloff": 0.85, "bandwidth_p": 2}}
    result["hash"] = object_hash(result)
    return result
