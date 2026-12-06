"""The same model execution path is used by the CLI and the Streamlit app."""

from hashlib import sha256
import json
import time

import numpy as np

from .bundle import NEURAL_KINDS, json_value


def prepare_clip(source, bundle, segment_start=None, genre="unknown"):
    from ..preprocessing import prepare_clip as preprocess_clip
    return preprocess_clip(source, segment_start=segment_start, genre=genre,
                           preprocess=bundle.preprocess, stats=bundle.stats,
                           genre_vocab=bundle.genre_vocab)


def _predict_scalar(bundle, clip):
    x_num = np.asarray(clip.x_num, dtype=np.float32)
    if x_num.shape != (148,) or not np.isfinite(x_num).all():
        raise ValueError("T148 입력은 finite인 148차원 벡터여야 합니다.")
    genre_id = int(clip.genre_id)
    if not 0 <= genre_id < len(bundle.genre_vocab):
        raise ValueError("bundle vocabulary에 없는 장르 ID입니다.")
    if bundle.kind in NEURAL_KINDS:
        import torch
        mel = np.asarray(clip.mel, dtype=np.float32)
        mask = np.asarray(clip.valid_frame_mask, dtype=bool)
        if mel.ndim != 3 or mel.shape[:2] != (1, 128) or mask.shape != (mel.shape[-1],):
            raise ValueError("Mel 또는 frame mask shape가 올바르지 않습니다.")
        if not np.isfinite(mel).all() or not mask.any():
            raise ValueError("Mel은 finite여야 하며 유효 프레임이 필요합니다.")
        bundle.model.eval()
        with torch.inference_mode():
            args = (torch.tensor(mel[None], device=bundle.device),
                    torch.tensor(x_num[None], device=bundle.device),
                    torch.tensor([genre_id], dtype=torch.long, device=bundle.device),
                    torch.tensor(mask[None], device=bundle.device))
            output = bundle.model(*args)
            if tuple(output.shape) != (1,):
                raise ValueError("모델 출력은 곡당 스칼라 [B]여야 합니다.")
            value = float(output.item())
    else:
        from ..models.trees import tree_input
        matrix = tree_input(x_num[None], np.array([genre_id]), len(bundle.genre_vocab),
                            include_genre=bundle.config.get("include_genre", bundle.config.get("use_genre", True)))
        value = float(bundle.model.predict(matrix)[0])
    if not np.isfinite(value):
        raise ValueError("모델이 유한하지 않은 예측을 반환했습니다.")
    return value


def predict_clip(bundle, clip):
    started = time.perf_counter()
    with bundle.lock:
        value = _predict_scalar(bundle, clip)
    inverse = float(np.expm1(value)) if value < np.log(np.finfo(float).max) else None
    return {"model_id": bundle.model_id, "model_kind": bundle.kind,
            "data_source": bundle.metadata.get("data_provenance", {}).get("source", "unspecified"),
            "model_hash": bundle.model_hash, "preprocess_hash": bundle.manifest["files"]["preprocess.json"],
            "source_hash": clip.source_hash, "clip_hash": clip.clip_hash,
            "segment_start_sec": float(clip.segment_start_sec), "valid_samples": int(clip.valid_samples),
            "genre": clip.genre, "genre_id": int(clip.genre_id),
            "predicted_log_listens": value, "predicted_listens_inverse": max(0.0, inverse) if inverse is not None else None,
            "units": {"predicted_log_listens": "log1p(listens)", "predicted_listens_inverse": "inverse-log estimate"},
            "qa": json_value(clip.qa), "device": bundle.device,
            "prediction_seconds": time.perf_counter() - started,
            "interpretation": "FMA 관측 청취 카운터의 모델 예측입니다. 미래 재생수나 Spotify 0–100점이 아닙니다."}


def explanation_key(bundle, clip, methods, options=None):
    payload = {"bundle": bundle.manifest, "input": clip.clip_hash, "genre": int(clip.genre_id),
               "segment": float(clip.segment_start_sec), "methods": sorted(methods), "options": options or {}}
    return sha256(json.dumps(json_value(payload), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def explain_clip(bundle, clip, methods, options=None):
    from ..xai import explain
    methods = list(dict.fromkeys(methods))
    unsupported = set(methods) - set(bundle.methods)
    if unsupported:
        raise ValueError(f"{bundle.kind} 모델에서 지원하지 않는 설명: {sorted(unsupported)}")
    options = dict(options or {})
    options.setdefault("device", bundle.device)
    options.setdefault("include_genre", bundle.config.get("include_genre", True))
    with bundle.lock:
        # XAI constructs new float32 tensors outside inference_mode.
        results = explain(bundle.model, bundle.kind, clip, bundle.background, methods, options)
    for result in results.values():
        result["method_options"] = dict(options)
        result["background_hash"] = bundle.manifest["files"]["xai/background.npz"]
    completed = sum(value.get("status") == "completed" for value in results.values())
    status = "completed" if completed == len(results) else ("partial" if completed else "failed")
    return {"model_id": bundle.model_id, "model_kind": bundle.kind, "model_hash": bundle.model_hash,
            "status": status,
            "clip_hash": clip.clip_hash, "genre_id": int(clip.genre_id),
            "cache_key": explanation_key(bundle, clip, methods, options),
            "target": "predicted_log_listens", "options": options, "methods": results,
            "scope": "결합 모델의 정형 설명은 오디오 고정, 오디오 설명은 T148·장르 고정입니다. 서로 더하지 않습니다."}
