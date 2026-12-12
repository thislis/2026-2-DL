"""Compare genre conditions without conflating label and audio changes."""

from html import escape
import json

import streamlit as st

from ..editing.genre_scores import explain_pair
from .ab_player import render_player


def _label(name):
    return "모름" if name == "unknown" else name


def _value(row):
    if "expected_grade" in row:
        return f"{row['expected_grade']:.3f}"
    count = row.get("predicted_listens_inverse")
    return f"{count:,.0f}회" if count is not None else "환산 불가"


def _change(first, second):
    if "expected_grade" in first:
        return f"{second['expected_grade'] - first['expected_grade']:+.3f}"
    a = first.get("predicted_listens_inverse")
    b = second.get("predicted_listens_inverse")
    return f"{b - a:+,.0f}회" if a is not None and b is not None else "환산 불가"


def show_preview(rows, target):
    first, second = rows[0], rows[-1]
    grade = "expected_grade" in first
    unit = "기대 등급" if grade else "예상 누적 재생 수"
    if len(rows) == 1:
        st.info(f"원곡과 같은 장르입니다. 원곡 {unit}은 {_value(first)}이며, 변환 뒤 음원 차이만 비교합니다.")
        return
    st.html(f"""
    <section style="background:#153635;color:#f8fbf5;padding:18px 22px;border-radius:16px">
      <div style="font-size:.92rem;color:#c6e4da">같은 원곡의 {unit} · 장르 설정만 변경</div>
      <div style="display:flex;align-items:center;gap:12px 24px;flex-wrap:wrap;margin-top:10px">
        <div>{escape(_label(first['genre']))}<br><b style="font-size:1.6rem">{_value(first)}</b></div>
        <span aria-hidden="true">→</span>
        <div>{escape(_label(target))}<br><b style="font-size:1.6rem">{_value(second)}</b></div>
        <b style="margin-left:auto;color:#deff9e;font-size:1.35rem">{_change(first, second)}</b>
      </div>
    </section>""")
    st.caption("등급별 확률을 가중평균했습니다. 위의 정수 등급과 계산 방식이 다릅니다." if grade
               else "원곡의 음향 특징은 그대로 두고 목표 장르만 적용했습니다.")


def _scores(scores):
    rows = scores["rows"]
    first, last = rows[0]["original"], rows[-1]["converted"]
    grade = "expected_grade" in first
    unit = "기대 등급" if grade else "예상 누적 재생 수"
    st.markdown(f"**음량 보정 후 {unit}**")
    st.table([{"장르 설정": _label(row["genre"]), "원곡": _value(row["original"]),
               "변환곡": _value(row["converted"]), "음원 변화": _change(row["original"], row["converted"])}
              for row in rows])
    if len(rows) > 1:
        st.write(f"원곡과 목표 장르의 변환곡을 비교한 전체 차이　**{_change(first, last)}**")
    st.caption("최종 비교는 양쪽을 같은 음량으로 맞춰 다시 계산하므로 사전 예측과 달라질 수 있습니다. "
               "실제 인기도 변화는 이 결과만으로 알 수 없습니다.")
    with st.expander("인기도 예측 변화 상세 분석"):
        names = {"audio": "원래 장르에서 음원만 변경", "label": "원곡에서 장르만 변경",
                 "audio_at_target": "목표 장르에서 음원만 변경", "label_after": "변환곡에서 장르만 변경",
                 "interaction": "장르와 음원의 상호작용", "total": "전체 변화"}
        st.table([{"비교 조건": name, "기대 등급 차이" if grade else "로그 재생 수 차이": f"{scores['effects'][key]:+.5f}"}
                  for key, name in names.items() if key in scores["effects"]])
        if len(rows) > 1:
            st.caption("전체 변화 = 원래 장르에서의 음원 변화 + 원곡의 장르 설정 변화 + 상호작용")
        if grade:
            st.table([{"장르": _label(row["genre"]), "음원": title,
                       **{f"{i}등급": f"{p:.1%}" for i, p in enumerate(row[key]["probabilities"], 1)}}
                      for row in rows for key, title in (("original", "원곡"), ("converted", "변환곡"))])


def _fmt(value, pattern=".1%"):
    return format(value, pattern) if value is not None else "판단 보류"


def _music(report):
    with st.expander("음악적 요소와 음질"):
        measurements = [("bpm", "BPM", ".2f"), ("key", "추정 조성", "s"),
                        ("centroid_hz", "스펙트럼 중심 (Hz)", ",.0f"),
                        ("bass_ratio", "250 Hz 미만 비중", ".1%"), ("high_ratio", "4 kHz 이상 비중", ".1%"),
                        ("dynamic_range_db", "활성 구간의 음량 폭 (dB)", ".2f")]
        rows = [{"항목": label, "원곡": _fmt(report["before"][key], fmt),
                 "변환곡": _fmt(report["after"][key], fmt)} for key, label, fmt in measurements]
        first, second = report["levels"]
        for key, label in (("lufs", "보정 음량 (LUFS)"), ("peak_dbtp", "보정 피크 (dBTP)")):
            rows.append({"항목": label, "원곡": _fmt(first[key], ".2f"), "변환곡": _fmt(second[key], ".2f")})
        st.table(rows)
        for name, key in (("원곡", "before"), ("변환곡", "after")):
            chords = report[key]["chords"]
            st.caption(name + " 추정 코드　" + "  ·  ".join(
                f"{c['start']:.1f}초 {c['label']}" for c in chords if c["label"] != "N"))
        st.json(report["applied"], expanded=False)
    with st.expander("원곡 보존도와 참조 음색"):
        m = report["preservation"]
        metrics = [("chroma", "음높이 분포"), ("melody", "주요 음높이"), ("chord", "추정 화음"),
                   ("beat", "박자 위치"), ("tone", "대역 분포")]
        st.table([{"비교 항목": label, "유사도": _fmt(m[key + "_similarity"]),
                   "비교 가능한 비율": _fmt(m[key + "_coverage"]) if key + "_coverage" in m else "—"}
                  for key, label in metrics])
        st.caption("음높이는 믹스에서 가장 강한 피크를 비교합니다. 코드·템포 추정에는 오차가 있으며 수치는 청취 품질을 보장하지 않습니다.")
        if "reference" in report:
            st.write(f"참조곡과의 대역 유사도　{_fmt(m['reference_before'])} → {_fmt(m['reference_after'])}")
        if "vocals" in report:
            vocals = report["vocals"]
            if vocals["level_rms"] < 1.e-6:
                st.caption("보컬 파트의 활성 신호가 부족해 보컬 보존을 판단할 수 없습니다.")
            else:
                st.caption("추정 보컬은 편집하지 않았습니다. 다른 파트로 새어 들어간 보컬은 바뀔 수 있습니다."
                           if vocals["estimated"] else "직접 올린 보컬 트랙을 편집에서 제외했습니다.")


def _xai(bundle, latest, timeout, busy):
    from .editor import _start

    labels = {"group-shap": "그룹 SHAP", "tree-shap": "트리 SHAP", "gradcam": "Grad-CAM", "ig": "IG"}
    options = [m for m in labels if m in bundle.methods]
    if not options:
        return
    with st.expander("XAI 분석 결과 비교"):
        method = st.radio("설명 방법", options, format_func=labels.get, horizontal=True, key="edit_xai_method")
        explanation = latest["xai"].get(method)
        if not explanation:
            if st.button("변환 전후 설명 계산", key="edit_explain_pair", disabled=busy):
                def work(job):
                    comparison = explain_pair(bundle, latest["result"].clips, method, job.checkpoint)
                    return {"explanation": comparison, "method": method}
                _start(latest["key"], "transfer_xai", work, timeout)
            return
        left, right = explanation["original"], explanation["converted"]
        temporal = method in ("gradcam", "ig")
        if left["all_zero"] or right["all_zero"]:
            st.info("한쪽 이상의 설명값이 모두 0입니다. 해당 음원의 강조 구간은 판단하기 어렵습니다.")
        if left["converged"] is False or right["converged"] is False:
            st.warning("설명 수치가 수렴하지 않은 결과가 있습니다.")
        st.caption(f"두 버전 모두 원래 장르 설정({_label(explanation['genre'])})을 사용했습니다.")
        if temporal:
            st.caption("유효 구간의 양의 Grad-CAM 또는 절대 IG 총합에서 각 1초 구간이 차지하는 비중입니다.")
        else:
            st.caption("각 버전의 오디오를 고정해 본 특성별 기여입니다. 이 차이의 합이 전체 예측 차이와 일치할 필요는 없습니다.")
        data = list(zip(left["names"], left["values"], right["values"], strict=True))
        if not temporal:
            data.sort(key=lambda row: abs(row[1] - row[2]), reverse=True)
        fmt = ".2%" if temporal else ".5f"
        st.dataframe([{"구간" if temporal else "특성": name, "원곡": format(a, fmt), "변환곡": format(b, fmt),
                       "차이": format(b - a, "+" + fmt)} for name, a, b in data], hide_index=True)


def show_result(latest, bundle, timeout, busy):
    result = latest["result"]
    record = result.report
    key = latest["key"] + record["native_pcm"]
    st.subheader("장르 변환 결과")
    render_player(result.tracks, 0., result.tracks[0].duration, key=key, transfer=True)
    for message in record["warnings"]:
        st.warning(message)
    pick = st.radio("어떤 음원이 더 마음에 드시나요?", ["원곡", "변환곡", "판단 유보"],
                    index=None, horizontal=True, key="edit_transfer_vote_" + key)
    _scores(record["scores"])
    _music(record)
    _xai(bundle, latest, timeout, busy)
    report = {**record, "selection": pick, "explanations": dict(latest["xai"])}
    with st.expander("변환 음원과 설정 저장"):
        for label, name, track in (("변환곡 WAV", "converted", result.tracks[1]),
                                   ("비교 원곡 WAV", "original", result.tracks[0]),
                                   ("보정 전 변환곡 WAV", "native", result.converted)):
            st.download_button(label, track.wav(), "genre-" + name + ".wav", mime="audio/wav",
                               key="edit_download_" + name)
        st.caption("보정 전 WAV는 피크가 0 dBFS를 넘을 수 있습니다. 비교할 때는 음량을 맞춘 두 파일을 사용하세요.")
        st.download_button("장르 변환 보고서 JSON", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                           "genre-transfer.json", mime="application/json", key="edit_transfer_json")
    return report
