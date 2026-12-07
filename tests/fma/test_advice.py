import json

import numpy as np
import pytest

from music_popularity.fma.advice import build_advice, render_advice_lines
from music_popularity.fma.inference.export import export_report

FAMILIES = ["chroma_stft", "chroma_cqt", "chroma_cens", "mfcc", "tonnetz",
            "spectral_contrast", "rms", "zero_crossing_rate", "spectral_centroid",
            "spectral_bandwidth", "spectral_rolloff", "genre"]


def shap_result(values, status="completed"):
    return {"status": status, "group_names": list(FAMILIES),
            "values": np.asarray(values, dtype=np.float64),
            "output_value": 4.2, "base_value": 4.0, "converged": True, "unit": "log_listens"}


def shap_explanations(values, status="completed"):
    return {"model_id": "test", "methods": {"group-shap": shap_result(values, status)}}


def test_build_advice_aggregates_families_into_dimensions():
    values = [.10, .02, .01, -.04, .02, .01, .005, .005, .09, .0, .0, -.02]
    advice = build_advice(shap_explanations(values))
    assert advice is not None
    dimensions = advice["dimensions"]
    assert [entry["dimension"] for entry in dimensions] == \
        ["harmony", "brightness", "timbre", "genre"]
    assert dimensions[0]["contribution"] == pytest.approx(.15)
    assert dimensions[0]["families"] == ["chroma_cens", "chroma_cqt", "chroma_stft", "tonnetz"]
    assert dimensions[2]["direction"] == "lowers"
    assert dimensions[3]["label"] == "장르 맥락"
    assert sum(entry["share"] for entry in dimensions) <= 1.0
    assert advice["output_value"] == pytest.approx(4.2)
    assert "인과" in advice["notes"]


def test_every_dimension_action_is_imperative():
    values = [.10, .02, .01, -.04, .02, .01, .005, .005, .09, .0, .0, -.02]
    advice = build_advice(shap_explanations(values))
    assert advice["summary"].startswith("가장 먼저 손볼 차원은")
    for entry in advice["dimensions"]:
        assert entry["action"].endswith("세요.")


def test_build_advice_returns_none_without_completed_group_shap():
    assert build_advice(None) is None
    assert build_advice({"methods": {}}) is None
    assert build_advice(shap_explanations(np.zeros(12), status="failed")) is None


def test_build_advice_reports_no_dominant_dimension():
    advice = build_advice(shap_explanations(np.full(12, 1e-6)))
    assert advice["dimensions"] == []
    assert "배경 분포와 비슷합니다" in advice["summary"]


def test_build_advice_rejects_unknown_group():
    result = shap_result(np.zeros(12))
    result["group_names"] = FAMILIES[:-1] + ["mystery"]
    with pytest.raises(ValueError, match="mystery"):
        build_advice({"methods": {"group-shap": result}})


def test_build_advice_rejects_length_mismatch():
    result = shap_result(np.zeros(11))
    with pytest.raises(ValueError, match="일치하지 않습니다"):
        build_advice({"methods": {"group-shap": result}})


def test_render_advice_lines_marks_direction_and_share():
    values = [.10, .02, .01, -.04, .02, .01, .005, .005, .09, .0, .0, -.02]
    advice = build_advice(shap_explanations(values))
    lines = render_advice_lines(advice)
    assert lines[0].startswith("가장 먼저 손볼 차원은")
    assert any("▲ 유지" in line and "화성·조성 색채" in line for line in lines)
    assert any("▼ 변경" in line and "음색·프로덕션 톤" in line for line in lines)
    assert any("기여 비중" in line for line in lines)


def test_export_report_writes_advice_section(tmp_path):
    prediction = {"predicted_log_listens": 4.2, "predicted_listens_inverse": 66.7}
    explanations = shap_explanations([.10, .02, .01, -.04, .02, .01, .005, .005, .09, .0, .0, -.02])
    target = tmp_path / "report"
    export_report(prediction, explanations, output=target)
    advice = json.loads((target / "advice" / "advice.json").read_text(encoding="utf-8"))
    assert advice["dimensions"][0]["dimension"] == "harmony"
    document = (target / "report.html").read_text(encoding="utf-8")
    assert "조언 (음악가 관점)" in document
    assert "화성·조성 색채" in document


def test_export_report_skips_advice_without_group_shap(tmp_path):
    target = tmp_path / "report"
    export_report({"predicted_log_listens": 4.2}, {"methods": {}}, output=target)
    assert not (target / "advice" / "advice.json").exists()
    assert "조언 (음악가 관점)" not in (target / "report.html").read_text(encoding="utf-8")
