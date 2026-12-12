"""Use one prepared audio input per waveform and only the labels the listener chose."""

from dataclasses import replace

import numpy as np

from ..inference import service
from ..inference.bundle import json_value


def _service(bundle):
    if bundle.config.get("variant") == "neighbors":
        raise ValueError("유사곡 통계가 없는 등급 A 또는 재생 수 모델이 필요합니다.")
    if bundle.kind == "stanine":
        from .. import stanine_inference
        return stanine_inference
    return service


def output_field(bundle):
    return "expected_grade" if bundle.kind == "stanine" else "predicted_log_listens"


def _predict(bundle, clip, genre):
    if genre != "unknown" and not bundle.genre_vocab.get(genre):
        raise ValueError("이 모델에 등록된 장르를 선택하세요.")
    if clip.genre != genre:
        gid = int(bundle.genre_vocab.get(genre, 0))
        clip = replace(clip, genre=genre, genre_id=gid, qa={**clip.qa, "genre_unknown": gid == 0})
    return _service(bundle).predict_clip(bundle, clip)


def _compact(prediction):
    fields = ("genre", "genre_id", "clip_hash", "predicted_log_listens", "predicted_listens_inverse",
              "predicted_grade", "expected_grade", "probabilities")
    return {k: prediction[k] for k in fields if k in prediction}


def preview(bundle, clip, original, target):
    """The pre-render label comparison refers to the user's unadjusted upload."""
    rows = [_compact(original)]
    if target and target != clip.genre:
        rows.append(_compact(_predict(bundle, clip, target)))
    return rows


def decompose(a, b, c, d):
    """Source and target rows of the 2 x 2 comparison, in audio-first order."""
    return dict(audio=c - a, label=b - a, audio_at_target=d - b,
                interaction=(d - b) - (c - a), total=d - a)


def score_pair(bundle, tracks, genre, target, checkpoint):
    if len(tracks) != 2:
        raise ValueError("비교할 원곡과 변환곡이 필요합니다.")
    labels = [genre]
    if target and target != genre:
        labels.append(target)
    output = output_field(bundle)
    rows = [{"genre": name} for name in labels]
    clips = []
    for slot, track in zip(("original", "converted"), tracks):
        checkpoint("predicting", "보정 음원 재분석 · " + ("원곡" if not clips else "변환곡"))
        clip = service.prepare_clip(track.wav(), bundle, segment_start=0, genre=genre)
        if clips and (clip.valid_samples != clips[0].valid_samples or
                      not np.array_equal(clip.valid_frame_mask, clips[0].valid_frame_mask)):
            raise ValueError("비교 음원의 유효 길이나 분석 프레임이 다릅니다.")
        clips.append(clip)
        for row in rows:
            row[slot] = _compact(_predict(bundle, clip, row["genre"]))
    a, c = (rows[0][key][output] for key in ("original", "converted"))
    effects = {"audio": c - a}
    if len(rows) == 2:
        b, d = (rows[1][key][output] for key in ("original", "converted"))
        effects = decompose(a, b, c, d)
        effects["label_after"] = d - c
    return json_value(dict(output=output, rows=rows, effects=effects, valid_samples=clips[0].valid_samples)), clips


def explain_pair(bundle, clips, method, checkpoint):
    """Explain matched originals and edits at the SAME initial label."""
    if len(clips) != 2 or clips[0].genre != clips[1].genre:
        raise ValueError("같은 장르 설정의 원곡과 변환곡이 필요합니다.")
    api = _service(bundle)
    records = []
    for index, clip in enumerate(clips):
        checkpoint("explaining", f"원래 장르 조건에서 {method} 계산 · {index + 1}/2")
        result = api.explain_clip(bundle, clip, [method])["methods"][method]
        if result["status"] != "completed":
            raise ValueError(result.get("error") or "두 음원의 설명을 모두 계산해야 비교할 수 있습니다.")
        values = np.asarray(result["values"])
        if not values.size or not np.isfinite(values).all():
            raise ValueError("설명 결과에 유효한 기여도가 없습니다.")
        if method in ("tree-shap", "group-shap"):
            names = result.get("group_names")
            if names is None or len(names) != values.size:
                names = result["feature_names"]
            series = values.ravel()
        else:
            # Sum relevance per second over valid frames only, using the same bins.
            valid = clip.valid_frame_mask.astype(bool)
            seconds = np.arange(len(valid))[valid] * bundle.preprocess.get("hop_length", 512) / clip.sample_rate
            timeline = np.abs(values[:, valid]) if method == "ig" else np.maximum(0, values[:, valid])
            series = np.bincount(seconds.astype(int), weights=timeline.sum(axis=0))
            if series.sum() > 0:
                series /= series.sum()
            names = [f"{i}–{i + 1}초" for i in range(len(series))]
        records.append(dict(names=list(names), values=series.tolist(), converged=result.get("converged"),
                            all_zero=bool(not np.any(series))))
    if records[0]["names"] != records[1]["names"]:
        raise ValueError("두 설명의 기준이 일치하지 않습니다.")
    return json_value(dict(method=method, genre=clips[0].genre, original=records[0], converted=records[1]))
