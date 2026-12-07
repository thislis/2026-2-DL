"""Turn completed group SHAP attributions into musician-facing advice.

T148 feature families are folded into dimensions a musician can act on
(harmony, timbre, brightness, dynamics, genre context). Every line is an
imperative, actionable instruction: keep the dimension that raises the
prediction, try the listed concrete moves for one that lowers it. The
suggestions are generic mappings, not causal promises or guarantees about
future plays.
"""

import numpy as np

DIMENSION_BY_FAMILY = {
    "chroma_stft": "harmony", "chroma_cqt": "harmony", "chroma_cens": "harmony",
    "tonnetz": "harmony", "mfcc": "timbre",
    "spectral_contrast": "brightness", "spectral_centroid": "brightness",
    "spectral_bandwidth": "brightness", "spectral_rolloff": "brightness",
    "rms": "dynamics", "zero_crossing_rate": "dynamics", "genre": "genre",
}

DIMENSION_LABELS = {
    "harmony": "화성·조성 색채", "timbre": "음색·프로덕션 톤",
    "brightness": "밝기·음역 분포", "dynamics": "음압·거칠기", "genre": "장르 맥락",
}

# 실행 지시문: 기여 방향(유지/변경)에 따라 곡별 카드에 그대로 붙습니다.
DIMENSION_ACTIONS = {
    "harmony": {
        "raises": "지금의 조성과 코드 색채를 유지하세요. 다음 섹션에서도 같은 계열의 코드와 텐션을 그대로 가져가세요.",
        "lowers": "코드 진행에 7th·9th 텐션을 한두 개 얹거나, 3도 위 관계조로 전조해 색채를 바꿔보세요.",
    },
    "timbre": {
        "raises": "지금의 프로덕션 톤을 유지하세요. 새 버전에서도 같은 악기 구성과 이퀄라이저 세팅을 가져가세요.",
        "lowers": "메인 악기 텍스처를 한 겹 빼고, 이퀄라이저로 200–400Hz 뭉개짐을 정리해 톤을 비워보세요.",
    },
    "brightness": {
        "raises": "현재의 밝기·음역 분포를 유지하세요. 마스터링 EQ는 지금 커브를 벗어나지 않게 두세요.",
        "lowers": "마스터 고역을 1–2dB 들어올리고, 벨·플럭·하이햇 같은 밝은 익을 후렴에 한 줄 추가해보세요.",
    },
    "dynamics": {
        "raises": "지금의 음압과 거칠기를 유지하세요. 마스터 음압과 컴프레서 세팅을 그대로 두세요.",
        "lowers": "컴프레서 비율을 낮춰 숨소리를 살리거나, 과변조로 질감을 굵게 만든 두 버전을 A/B로 비교해보세요.",
    },
    "genre": {
        "raises": "이 장르 포지셔닝을 유지하세요. 발매·표기와 앱의 장르 선택을 지금 장르로 두세요.",
        "lowers": "포지셔닝을 다른 장르 표기로 바꿔보고, 앱 왼쪽의 장르 선택을 바꿔 같은 음원의 예측 변화를 비교해보세요.",
    },
}

MIN_ABS_CONTRIBUTION = 1e-4
MIN_SHARE = 0.05
MAX_DIMENSIONS = 5


def build_advice(explanations):
    """Return the advice card dict, or None when group-shap did not complete."""
    result = (explanations or {}).get("methods", {}).get("group-shap")
    if not result or result.get("status") != "completed":
        return None
    names = list(result["group_names"])
    values = np.asarray(result["values"], dtype=np.float64).reshape(-1)
    if len(names) != len(values):
        raise ValueError("group-shap 기여도와 그룹 이름 수가 일치하지 않습니다.")
    unknown = sorted(set(names) - set(DIMENSION_BY_FAMILY))
    if unknown:
        raise ValueError(f"알 수 없는 feature group입니다: {unknown}")
    totals, families = {}, {}
    for name, value in zip(names, values):
        dimension = DIMENSION_BY_FAMILY[name]
        totals[dimension] = totals.get(dimension, 0.0) + float(value)
        families.setdefault(dimension, set()).add(name)
    total_abs = sum(abs(value) for value in totals.values())
    dimensions = []
    for dimension, contribution in sorted(totals.items(), key=lambda item: -abs(item[1])):
        share = abs(contribution) / total_abs if total_abs else 0.0
        if abs(contribution) < MIN_ABS_CONTRIBUTION or share < MIN_SHARE:
            continue
        direction = "raises" if contribution >= 0 else "lowers"
        dimensions.append({
            "dimension": dimension, "label": DIMENSION_LABELS[dimension],
            "families": sorted(families[dimension]),
            "contribution": contribution, "share": share, "direction": direction,
            "action": DIMENSION_ACTIONS[dimension][direction],
        })
    dimensions = dimensions[:MAX_DIMENSIONS]
    if dimensions:
        first = dimensions[0]
        summary = (f"가장 먼저 손볼 차원은 {first['label']}입니다. "
                   f"아래 지시부터 순서대로 시도해보세요.")
    else:
        summary = ("이 곡에서 모델이 반응하는 차원이 배경 분포와 비슷합니다. "
                   "지금 상태를 유지하고, 다른 30초 구간으로 다시 분석해보세요.")
    return {
        "target": "predicted_log_listens", "unit": result.get("unit", "log_listens"),
        "output_value": float(result["output_value"]), "base_value": float(result["base_value"]),
        "converged": bool(result.get("converged", False)),
        "dimensions": dimensions, "summary": summary,
        "notes": "기여도 단위는 log_listens이며 이 카드는 모델의 입력 반응 설명입니다. "
                 "지시문은 인과 효과가 아니라 일반적인 제작 선택지(illustrative)입니다.",
    }


def render_advice_lines(advice):
    """Plain-text advice lines for the HTML report section."""
    lines = [advice["summary"]]
    for entry in advice["dimensions"]:
        arrow = "▲ 유지" if entry["direction"] == "raises" else "▼ 변경"
        lines.append(f"{arrow} {entry['label']} {entry['contribution']:+.3f} {advice['unit']}"
                     f" (기여 비중 {entry['share']:.0%}) — {entry['action']}")
    return lines
