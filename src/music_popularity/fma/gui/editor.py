"""Session-local controls for the listening and editing experiment."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np
import streamlit as st

from ..common import object_hash
from ..editing import propose, workers
from ..editing.compare import Request, compare
from ..editing.source import Audio, read_audio
from ..editing.stems import FOUR_PARTS, PART_NAMES, separated_stems, uploaded_stems
from .jobs import submit


GOALS = {"auto": "직접 찾아보기", "high": "밝기 조절", "low_mid": "저중역 조절",
         "vocal": "보컬 또렷하게", "balance": "악기 밸런스", "reference": "참조곡 느낌"}
BANDS = {"high": "고역", "low_mid": "저중역"}
LISTEN_FOR = {
    "high": "심벌이나 목소리의 자음에 귀를 기울여 보세요. 소리가 선명하게 들리는지, 날카롭게 느껴지는지 비교해 보세요.",
    "low_mid": "베이스와 코드 악기를 함께 들어 보세요. 소리의 두께를 유지하면서 각 음이 구별되는 쪽을 골라 보세요.",
    "vocal": "같은 가사가 더 잘 들리는지, 반주가 너무 멀어지지 않는지 비교해 보세요.",
    "balance": "조절한 파트가 다른 소리를 가리거나 박자가 묻히지 않는지 들어 보세요.",
    "reference": "참조곡을 다시 듣고 원하는 톤에 가까워졌는지, 원곡의 느낌이 남아 있는지 비교해 보세요.",
}
BACKENDS = {"uploaded": "직접 내보낸 스템", "htdemucs": "HTDemucs", "scnet": "SCNet"}
TYPES = ["wav", "flac", "mp3"]


def _time(seconds):
    minutes, rest = divmod(round(seconds, 1), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def collect_edit(result):
    state = st.session_state.get("editor")
    if not state or result["key"] != state.get("pending"):
        return
    state.pop("pending")
    if result["kind"] == "transfer":
        state["transfer"] = result
    elif result["kind"] == "transfer_xai":
        current = state.get("transfer")
        if current and current["key"] == result["key"]:
            current["xai"][result["method"]] = result["explanation"]
    elif result["kind"] == "parts":
        state["parts"] = result
    else:
        state["comparison"] = result
        state["scores"] = result["scores"]


def _start(key, kind, work, timeout):
    state = st.session_state["editor"]
    state["pending"] = key
    if kind in ("parts", "comparison"):
        state.pop("comparison", None)
    st.session_state.pop("report", None)
    st.session_state.pop("edit_error", None)

    def run(job):
        return dict(key=key, kind=kind, **work(job))

    st.session_state["job"] = submit(st.session_state["input_key"], run, timeout)
    st.session_state["job_kind"] = "edit"
    st.rerun()


def _read_reference():
    file = st.file_uploader("원하는 소리의 참조곡", type=TYPES, key="edit_reference")
    if file is None:
        st.caption("비슷한 악기 구성이 들리는 참조곡을 올리세요. 최소 2초, 최대 10분입니다.")
        return None, None
    offset = st.number_input("참조곡 시작 (초)", min_value=0., step=1., key="edit_ref_offset")
    duration = st.slider("참조 길이 (초)", min_value=2, max_value=30, value=10, key="edit_ref_len")
    content = file.getvalue()
    key = object_hash([sha256(content).hexdigest(), offset, duration])
    state = st.session_state["editor"]
    if state.get("ref_key") != key:
        state["reference"] = read_audio(content, offset, min_seconds=2, duration=duration)
        state["ref_key"] = key
    reference = state["reference"]
    st.audio(reference.wav())
    return reference, key


def _uploads(goal, prefix="edit_file_"):
    if goal == "vocal":
        pair = ("vocals", "backing")
    else:
        pair = ("drums", "rest")
    labels = [" + ".join(PART_NAMES[p] for p in pair), "보컬 · 드럼 · 베이스 · 나머지 악기"]
    if goal == "reference":
        st.write("참조곡 스템" if prefix == "edit_ref_file_" else "원곡 스템")
        parts = FOUR_PARTS
    else:
        mode = st.radio("스템 구성", labels, horizontal=True, key="edit_layout_" + goal)
        parts = pair if mode == labels[0] else FOUR_PARTS
    st.caption("해당 곡과 시작점, 길이, 채널 수, 샘플레이트가 같은 파일을 넣어 주세요.")
    files = {}
    columns = st.columns(2)
    for index, name in enumerate(parts):
        item = columns[index % 2].file_uploader(PART_NAMES[name], type=TYPES, key=prefix + name)
        if item is not None:
            files[name] = item.getvalue()
    return files if len(files) == len(parts) else None


def _parts(audio, goal, reference, ref_key, device, timeout, busy):
    available = workers.available()
    choice = [key for key in ("htdemucs", "scnet") if available.get(key)]
    choice.append("uploaded")
    backend = st.radio("파트 준비", choice, horizontal=True, format_func=BACKENDS.get, key="edit_backend")
    inputs = ref_inputs = None
    if backend == "uploaded":
        inputs = _uploads(goal)
        if reference:
            ref_inputs = _uploads(goal, "edit_ref_file_")
        if not inputs or (reference and not ref_inputs):
            return None
        version = [{name: sha256(value).hexdigest() for name, value in files.items()}
                   for files in (inputs, ref_inputs) if files]
    else:
        version = workers.version(backend)
        st.caption("보컬·드럼·베이스·나머지 악기로 분리합니다. 추정한 파트에는 다른 악기 소리가 섞일 수 있습니다.")
    state = st.session_state["editor"]
    key = object_hash([st.session_state["input_key"], backend, device, version, ref_key])
    parts = state.get("parts")
    if not parts or parts["key"] != key:
        label = "스템 확인하기" if inputs else "파트 분리하기"
        if st.button(label, type="primary", disabled=busy, key="edit_parts"):
            def prepare(job):
                job.checkpoint("separating", "원곡의 파트를 준비하는 중")
                source = (uploaded_stems(audio, inputs) if inputs else
                          separated_stems(audio, backend, device, job.checkpoint))
                ref = None
                if reference:
                    job.checkpoint("separating", "참조곡의 파트를 준비하는 중")
                    ref = (uploaded_stems(reference, ref_inputs) if ref_inputs else
                           separated_stems(reference, backend, device, job.checkpoint))
                return {"source": source, "ref": ref}
            _start(key, "parts", prepare, timeout)
        return None

    stems = parts["source"]
    if stems.diagnostics["use_stem_sum"]:
        st.info("스템 합이 원곡의 마스터와 달라 이번 비교의 기준을 스템 합으로 바꿨습니다.")
    if parts["ref"] and parts["ref"].diagnostics["use_stem_sum"]:
        st.info("참조곡의 마스터와 스템 합이 달라 참조 기준으로 스템 합을 사용합니다.")
    if goal == "vocal":
        target = "backing"
    else:
        target = st.radio("조절할 파트", list(stems.parts), format_func=PART_NAMES.get,
                          horizontal=True, key="edit_target")
    protected = False
    if backend == "uploaded" and target != "vocals" and "vocals" in stems.parts:
        protected = st.checkbox("보컬 트랙 고정", value=True, key="edit_lock_vocals")
    with st.expander("조절할 파트와 나머지 소리 확인"):
        part = stems.part(target)
        st.caption(PART_NAMES[target])
        st.audio(stems.audio.with_pcm(part).wav())
        st.caption("나머지 소리")
        st.audio(stems.audio.with_pcm(stems.audio.pcm - part).wav())
    model = False
    if goal == "reference" and available.get("stemfx") and reference.duration >= 10:
        model = st.checkbox("StemFX 설정도 비교", value=True, key="edit_style")
    return stems, parts["ref"], target, protected, model, key


def _interval(audio, observations, goal):
    options = ["전체 구간", "직접 지정"]
    labels = []
    if goal == "auto":
        for item in observations:
            labels.append(f"{_time(audio.start + item.start)}–{_time(audio.start + item.end)} · {BANDS[item.band]}")
    choice = st.radio("비교할 구간", labels + options, key="edit_interval_" + goal, horizontal=True)
    if choice in labels:
        item = observations[labels.index(choice)]
        return item.start, item.end, item
    if choice == "전체 구간":
        return 0., audio.duration, None
    first, last = st.slider("클립 안에서 편집할 구간 (초)", 0., float(np.floor(audio.duration * 100) / 100),
                            (2., 12.), step=.1, key="edit_range")
    if last - first < .4:
        raise ValueError("0.4초 이상 선택하세요.")
    return first, last, None


def _settings(audio, goal, observations, target, use_model, protect):
    start, end, item = _interval(audio, observations, goal)
    if goal == "auto":
        if item:
            goal = item.band
        else:
            goal = st.radio("살펴볼 대역", list(BANDS), format_func=BANDS.get,
                            horizontal=True, key="edit_band")
    st.caption(f"원곡 {_time(audio.start + start)}–{_time(audio.start + end)} · "
               f"{audio.rate:,} Hz · {'스테레오' if audio.pcm.shape[1] == 2 else '모노'}")
    with st.expander("편집 전 구간 들어보기"):
        region = audio.pcm[round(start * audio.rate):round(end * audio.rate)]
        st.audio(Audio(region, audio.rate).wav())
    if goal in BANDS:
        item = item or propose.manual_observation(audio, start, end, goal)
        if item is None:
            raise ValueError("이 구간의 대역 에너지가 부족합니다. 다른 대역이나 구간을 골라 주세요.")
        st.write(item.description)
        st.caption(f"전체 믹스의 {item.frequency:,.0f} Hz 부근을 조절합니다. 보컬의 음색도 바뀔 수 있습니다.")
    if goal == "vocal":
        st.write("반주를 낮춘 안과 보컬·반주가 겹치는 중역만 줄인 안을 비교합니다.")
    if goal == "reference" and use_model and end - start < 10:
        st.caption("10초 미만의 구간에는 대역 맞춤만 적용합니다.")
        use_model = False

    direction, strength, section = 0, None, ""
    with st.expander("편집 세부 설정"):
        section = st.text_input("구간 이름 (선택)", max_chars=50, key="edit_section")
        if goal in (*BANDS, "balance"):
            direction = st.radio("방향", [0, -1, 1], horizontal=True, key="edit_direction",
                                 format_func={0: "양방향 비교", -1: "낮추기", 1: "높이기"}.get)
        if goal != "reference":
            adaptive = direction and goal in BANDS and item.baseline_db is not None
            label = "측정값에 맞춰 강도 설정" if adaptive else "기본 변화량 1.5 dB 사용"
            auto = st.checkbox(label, value=True, key="edit_auto_strength")
            if not auto:
                strength = st.slider("변화량 (dB)", .5, 3., 1.5, step=.5, key="edit_strength")
        st.caption("편집 구간 양끝 30 ms에 전환을 적용하고 구간 밖은 원본을 유지합니다.")
    return Request(goal, start, end, target, direction, strength, use_model, protect, item, section)


def _prediction_table(record):
    rows = []
    labels = ["비교 원본", "A안", "B안"]
    for index, (prediction, levels) in enumerate(zip(record["predictions"], record["levels"])):
        row = {"버전": labels[index], "음량 (LUFS)": round(levels["lufs"], 2),
               "피크 (dBTP)": round(levels["peak_dbtp"], 2)}
        if "expected_grade" in prediction:
            row.update({"기대 등급": round(prediction["expected_grade"], 3),
                        "기대 등급 변화": f'{prediction["delta"]:+.4f}'})
        else:
            count = prediction.get("predicted_listens_inverse")
            row.update({"재생 수 환산": f"{count:,.0f}회" if count is not None else "계산 불가",
                        "로그 예측 변화": f'{prediction["delta"]:+.4f}'})
            if "control_floor" in record:
                row["대조 실험과 비교"] = ("기준" if index == 0 else
                                     "대조 변화 범위 안" if prediction["within_control_range"] else "대조 범위 초과")
        rows.append(row)
    st.table(rows)
    if "control_floor" in record:
        st.caption(f"이 모델의 CPU 음량 대조 48건에서 관측한 절대 로그 변화의 95백분위는 {record['control_floor']:.6f}입니다.")
    if "probabilities" in record["predictions"][0]:
        st.table([{"버전": labels[i], **{f"{k}등급": f"{v:.1%}" for k, v in enumerate(p["probabilities"], 1)}}
                  for i, p in enumerate(record["predictions"])])
    st.caption("같은 음량으로 맞춘 전체 클립을 다시 분석했습니다. 이 값은 해당 모델의 반응이며 실제 재생 수 증가를 뜻하지 않습니다.")


def _display(result, key):
    from .ab_player import render_player

    record = result.record
    request = record["request"]
    for message in record["notes"]:
        st.caption(message)
    if not result.tracks:
        st.info("목표에 맞는 변화가 확인되지 않아 원곡을 유지합니다.")
        report = result.report("원곡 유지")
        st.download_button("보류 내역 JSON", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                           file_name="comparison.json", mime="application/json", key="edit_held")
        return report
    if request["section"]:
        st.text(request["section"])
    st.write(LISTEN_FOR[request["goal"]])
    render_player(result.tracks, request["start"], request["end"], key=key)
    for name, item in zip(("A안", "B안"), record["variants"]):
        change = ""
        if request["goal"] in ("high", "low_mid", "balance"):
            change = " 줄이기" if item["effect"]["gain_db"] < 0 else " 높이기"
        st.markdown(f"**{name} · {item['label']}{change}**　{item['description']}")
        st.caption(f"{item['metric']}　{item['before']:.3f} → {item['after']:.3f}")
    choices = ["원곡 유지", "A안", "B안"][:len(result.tracks)] + ["차이를 모르겠음"]
    pick = st.radio("어떤 소리를 남길까요?", choices, index=None, horizontal=True, key="edit_pick_" + key)
    with st.expander("모델 반응 보기"):
        _prediction_table(record)
    report = result.report(pick)
    if not pick:
        st.caption("위에서 청취 결과를 선택하면 편집 설정과 음원을 저장할 수 있습니다.")
        return report
    with st.expander("설정과 음원 저장"):
        st.download_button("편집 비교 JSON", json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                           file_name="comparison.json", mime="application/json", key="edit_json")
        if pick != choices[-1]:
            index = choices.index(pick)
            file_id = ("original", "a", "b")[index]
            if index:
                selected = record["variants"][index - 1]
                st.code(f"{PART_NAMES[request['target']]} · {selected['description']}\n"
                        f"{request['start']:g}–{request['end']:g}초 · 양끝 30 ms 전환", language=None)
                delta = result.raw[index].pcm - result.raw[0].pcm
                st.caption("변경된 소리만 듣기")
                st.audio(result.raw[0].with_pcm(delta).wav())
            st.download_button("선택한 비교용 WAV", result.tracks[index].wav(),
                               file_name=f"matched-{file_id}.wav", mime="audio/wav", key="edit_matched")
            st.download_button("음량 보정 전 WAV", result.raw[index].wav(),
                               file_name=f"native-{file_id}.wav", mime="audio/wav", key="edit_native")
    return report


def panel(bundle, source, clip, explanations, timeout=600, *, prediction=None):
    """All caches containing PCM die with the input or the Streamlit session."""
    session = st.session_state
    old = session.pop("edit_report", None)
    try:
        state = session.setdefault("editor", {})
        if "audio" not in state:
            state["audio"] = read_audio(source, clip.segment_start_sec)
        pages = {"edit": "편집 제안", "transfer": "장르 변환"}
        page = st.radio("음원 작업", list(pages), format_func=pages.get, horizontal=True,
                        key="edit_workspace", label_visibility="collapsed",
                        disabled="job" in session and session.get("job_kind") == "edit")
        if session.get("edit_error"):
            st.error(session["edit_error"])
        if page == "transfer":
            from .genre_panel import transfer_panel
            report = transfer_panel(bundle, clip, prediction, state, timeout)
        else:
            report = _controls(bundle, clip, explanations, timeout)
    except (OSError, ValueError, RuntimeError) as exc:
        st.info(str(exc))
        report = None
    if report is not None:
        session["edit_report"] = report
    if report != old:
        session.pop("report", None)
        session.get("stanine_analysis", {}).pop("report", None)


def _controls(bundle, clip, explanations, timeout):
    session = st.session_state
    state = session.setdefault("editor", {})
    busy = "job" in session
    audio = state["audio"]
    st.subheader("이 곡, 어떻게 손볼까?")
    goal = st.radio("편집 목표", list(GOALS), format_func=GOALS.get, key="edit_goal",
                    horizontal=True, label_visibility="collapsed")
    observations = []
    if goal == "auto":
        observations = propose.observe(audio, explanations)
        if not observations:
            st.caption("지속적으로 달라지는 대역이 뚜렷하지 않습니다. 원하는 구간을 직접 골라 보세요.")
    reference, ref_key = None, None
    need_parts = goal in ("vocal", "balance")
    if goal == "reference":
        reference, ref_key = _read_reference()
        if reference is None:
            return None
        need_parts = st.checkbox("같은 악기의 톤 맞추기", key="edit_match_part")
    stems, ref_parts, target, protected, model, parts_key = None, None, "mix", False, False, None
    if need_parts:
        preparation = _parts(audio, goal, reference, ref_key, str(bundle.device), timeout, busy)
        if preparation is None:
            return None
        stems, ref_parts, target, protected, model, parts_key = preparation
    request = _settings(stems.audio if stems else audio, goal, observations, target, model, protected)
    key = object_hash([session["input_key"], audio.start_frame, len(audio.pcm), parts_key, ref_key,
                       asdict(request), workers.version("stemfx") if request.use_model else None])
    comparison = state.get("comparison")
    if comparison and comparison["key"] == key:
        return _display(comparison["result"], key)
    if st.button("편집본 만들고 비교하기", type="primary", disabled=busy, key="edit_compare"):
        scores = state.get("scores", {}).copy()

        def run(job):
            result = compare(audio, request, bundle, clip.genre, stems=stems, reference=reference,
                             reference_stems=ref_parts, checkpoint=job.checkpoint, cache=scores,
                             source_hash=clip.source_hash)
            return {"result": result, "scores": scores}

        _start(key, "comparison", run, timeout)
    return None
