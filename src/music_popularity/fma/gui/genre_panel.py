"""Optional arrangement controls shared by grade A and play-count prediction."""

from dataclasses import asdict, replace
from hashlib import sha256

import streamlit as st

from ..common import object_hash
from ..editing import arrange, cover, music_metrics, workers
from ..editing.genre_scores import preview
from ..editing.genre_styles import text_styles
from ..editing.stems import separated_stems, uploaded_stems
from ..editing.transfer import Transfer, transform
from . import editor
from .genre_results import show_preview, show_result


_MODES = {"genre": "목표 장르 선택", "reference": "참조곡 기반 전환", "text": "텍스트 기반 전환"}
_ENGINES = {"mix": "음색 조절", "arrange": "악기별 재편곡", "cover": "ACE-Step Cover",
            "stemfx": "StemFX 악기 음색"}
_PARTS = {"drums": "드럼", "bass": "베이스", "other": "반주 악기", "tone": "믹싱 스타일"}


def _targets(bundle, clip, prediction, state):
    mode = st.radio("전환 방식", list(_MODES), format_func=_MODES.get,
                    horizontal=True, key="edit_transfer_mode")
    target = st.selectbox("목표 장르" if mode == "genre" else "예측용 목표 장르 (선택)",
                          [name for name, gid in bundle.genre_vocab.items() if gid],
                          index=None, key="edit_target_genre_" + mode,
                          placeholder="장르를 선택하세요" if mode == "genre" else "원곡의 장르 설정 유지")
    if mode == "genre" and not target:
        st.caption("원곡 장르가 모름이어도 괜찮습니다. 선택한 장르만 원곡에 대입해 예측합니다.")
        return None
    if target:
        cache = state.setdefault("previews", {})
        if target not in cache:
            cache[target] = preview(bundle, clip, prediction, target)
        show_preview(cache[target], target)
    else:
        st.caption("목표 장르를 생략하면 최종 비교에서 원래 장르 설정만 사용합니다.")
    return mode, target


def _style(mode, target):
    choices = ["mix", "arrange"]
    preferred = "arrange"
    reference = ref_key = None
    prompt = ""
    if mode == "reference":
        reference, ref_key = editor._read_reference()
        if reference is None:
            return None
        preferred = "mix"
        if reference.duration >= 10 and workers.available().get("stemfx"):
            choices.append("stemfx")
        st.caption("음색 조절은 참조 대역에 맞추고 재편곡은 참조곡에서 4/4 강세 패턴을 가져옵니다.")
    elif mode == "text":
        prompt = st.text_area("원하는 음악 스타일", max_chars=500, key="edit_style_prompt",
                              placeholder="예시  잔잔한 재즈와 Lo-fi 힙합, 따뜻한 음색")
        st.caption("로컬에서는 장르·세부 스타일과 밝게, 따뜻하게, 저음 강조, 부드럽게 등의 키워드를 읽습니다. "
                   "악기 선택과 보존 조건은 아래에서 직접 지정하세요.")
        if not prompt.strip():
            return None
        terms = text_styles(prompt, arrange.STYLES)
        if terms:
            st.caption("인식한 스타일  ·  " + " / ".join(s or k for k, s in terms.items()))
        if not any(k in arrange.STYLES for k in terms):
            choices = ["mix"] if terms else []
            preferred = "mix"
    elif target not in arrange.STYLES:
        choices = []

    if cover.available():
        choices.append("cover")
    elif choices:
        st.caption("생성형 Cover를 쓰려면 docs/genre-transfer/cover-setup.md의 로컬 모델을 준비하세요.")
    if not choices:
        st.info("이 스타일에는 로컬 ACE-Step 설치가 필요합니다. 바로 재편곡할 수 있는 장르는 "
                "Electronic, Pop, Hip-Hop, Rock, Jazz, Folk입니다. 설치 방법은 docs/genre-transfer/cover-setup.md에 있습니다.")
        return None
    engine = st.radio("처리 방법", choices, index=choices.index(preferred) if preferred in choices else 0,
                      horizontal=True, format_func=_ENGINES.get,
                      key="edit_transfer_engine_" + mode + "_" + "_".join(choices))
    style = ""
    if mode == "genre" and target in arrange.STYLES and engine != "mix":
        style = st.selectbox("세부 스타일", arrange.STYLES[target], key="edit_substyle_" + target)
    if engine == "mix":
        st.caption("연주를 유지하고 음색만 조절합니다. 원곡 전체에 적용하면 보컬 음색도 달라집니다.")
    elif engine == "arrange":
        st.caption("원래 박자에 맞춰 선택한 파트만 바꿉니다. 고정 템포의 4/4 곡에 적합합니다.")
    elif engine == "stemfx":
        st.caption("두 곡에서 같은 악기를 분리해 효과 하나를 가져옵니다. 허용된 효과가 없으면 대역 맞춤을 시도합니다.")
    else:
        st.caption("로컬 생성 모델로 다시 연주합니다. 멜로디·화음·템포 보존은 생성 조건이며 결과가 달라질 수 있습니다.")
    return engine, style, prompt, reference, ref_key


def _options(mode, engine, audio, before):
    strength = st.slider("전환 강도", 5, 100, 55, step=5, format="%d%%", key="edit_transfer_strength")
    parts = ()
    if engine == "stemfx":
        part = st.radio("음색을 가져올 악기", ["drums", "bass", "other"], format_func=_PARTS.get,
                        horizontal=True, key="edit_transfer_instrument")
        parts = (part,)
    if engine == "arrange":
        choices = ["drums", "tone"] if mode == "reference" else list(_PARTS)
        default = choices if mode == "text" else choices[:2]
        parts = tuple(st.multiselect("변경할 요소", choices, default=default, format_func=_PARTS.get,
                                     key="edit_parts_select_" + mode))
        if not parts:
            st.info("변경할 요소를 하나 이상 선택하세요.")
            return None
        if mode == "reference" and "drums" in parts:
            st.caption("참조곡에서 추정한 16분음표별 강세를 원곡 드럼의 레벨에 적용합니다.")
    locked = []
    with st.expander("원곡 보존과 박자 설정", expanded=engine != "mix"):
        if engine in ("arrange", "stemfx"):
            locked.append("vocals")
            st.caption("보컬은 편집 대상에서 제외합니다. 분리된 반주에 보컬이 섞이면 일부 소리가 바뀔 수 있습니다.")
        elif st.checkbox("보컬을 분리해 원래 트랙 유지", value=engine == "cover", key="edit_protect_voice_" + engine):
            locked.append("vocals")
        if engine == "cover":
            locked.extend(st.multiselect("생성 시 유지 요청", ["melody", "chords", "bpm"],
                                         default=["melody", "chords", "bpm"],
                                         format_func={"melody": "멜로디", "chords": "코드 진행", "bpm": "BPM"}.get,
                                         key="edit_cover_locks"))
        else:
            locked.extend(("melody", "chords", "bpm"))
            st.caption("원래 멜로디와 코드를 다시 쓰지 않고 재생 속도를 유지합니다. 변환 뒤 추정값을 대조합니다.")
        bpm, downbeat = before["bpm"], before["downbeat"]
        if engine == "arrange" or (engine == "cover" and "bpm" in locked):
            if not before["downbeat_reliable"] and engine == "arrange":
                st.caption("첫 박이 불확실합니다. 아래에서 클립의 마디 시작을 맞춰 주세요.")
            left, right = st.columns(2)
            bpm = left.number_input("원곡 BPM", min_value=30., max_value=300.,
                                    value=float(bpm) if bpm else None, step=1., key="edit_grid_bpm")
            if engine == "arrange":
                downbeat = right.number_input("첫 박 위치 (클립 안 초)", 0., audio.duration - .001,
                                              value=float(downbeat), step=.01, key="edit_grid_start")
            if bpm is None:
                st.info("템포를 판단하기 어렵습니다. BPM을 입력해 주세요.")
                return None
    return strength / 100., parts, tuple(locked), bpm, downbeat


def _separation(spec, bundle):
    if not spec.needs_stems:
        return None, None, None
    available = workers.available()
    methods = [name for name in ("htdemucs", "scnet") if available[name]] + ["uploaded"]
    backend = st.radio("악기 트랙 준비", methods, format_func=editor.BACKENDS.get,
                       horizontal=True, key="edit_transfer_backend")
    files = None
    if backend == "uploaded":
        files = editor._uploads("reference" if spec.engine in ("arrange", "stemfx") else "vocal",
                                "edit_transfer_stem_")
        if not files:
            return None
        version = {name: sha256(value).hexdigest() for name, value in files.items()}
    else:
        version = workers.version(backend)
        st.caption("첫 생성 때 악기를 분리합니다. 같은 곡의 설정을 조절할 때는 준비한 트랙을 재사용합니다.")
    key = object_hash([st.session_state["input_key"], backend, str(bundle.device), version])
    return backend, key, files


def transfer_panel(bundle, clip, prediction, state, timeout):
    st.subheader("어떤 스타일로 바꿀까요?")
    selection = _targets(bundle, clip, prediction, state)
    if not selection:
        return None
    mode, target = selection
    style_inputs = _style(mode, target)
    if not style_inputs:
        return None
    engine, style, prompt, reference, ref_key = style_inputs
    audio = state["audio"]
    if "music" not in state:
        state["music"] = music_metrics.analyze(audio)
    before = state["music"]
    tempo = f"{before['bpm']:.1f} BPM" if before["bpm"] else "템포 미확인"
    st.caption(f"원곡 {editor._time(audio.start)}–{editor._time(audio.start + audio.duration)}  ·  "
               f"{tempo}  ·  추정 조성 {before['key']}")
    options = _options(mode, engine, audio, before)
    if not options:
        return None
    strength, parts, protect, bpm, downbeat = options
    spec = Transfer(mode=mode, engine=engine, target=target, style=style, prompt=prompt, strength=strength,
                    parts=parts, protect=protect, bpm=bpm, downbeat=downbeat)
    choice = _separation(spec, bundle)
    if choice is None:
        return None
    backend, prep_key, files = choice
    ref_files = ref_prep_key = None
    if engine == "stemfx":
        if files:
            ref_files = editor._uploads("reference", "edit_ref_file_")
            if not ref_files:
                return None
        ref_prep_key = object_hash([prep_key, ref_key, workers.version("stemfx"),
                                   {k: sha256(v).hexdigest() for k, v in (ref_files or {}).items()}])
    key = object_hash([st.session_state["input_key"], ref_key, prep_key, ref_prep_key, asdict(spec)])
    latest = state.get("transfer", {})
    active = latest.get("key") == key
    busy = "job" in st.session_state
    prescores = state["previews"][target] if target else None
    if active and (engine in ("mix", "stemfx") or engine == "arrange" and (mode == "reference" or "drums" not in parts)):
        st.caption("강도나 목표를 바꾸면 새 설정으로 비교할 수 있습니다.")
    elif st.button("다시 생성" if active else "장르 변환 음원 생성", type="primary",
                   key="edit_transfer_run", disabled=busy):
        stems = latest.get("prepared") if prep_key and latest.get("prep_key") == prep_key else None
        if active:
            spec = replace(spec, seed=latest["result"].report["request"]["seed"] + 1)

        def render(job):
            prepared = stems
            if backend and prepared is None:
                job.checkpoint("separating", "악기 트랙 준비 중")
                prepared = (uploaded_stems(audio, files) if files else
                            separated_stems(audio, backend, str(bundle.device), job.checkpoint))
            ref_stems = None
            if ref_prep_key:
                if latest.get("ref_prep_key") == ref_prep_key:
                    ref_stems = latest["ref_stems"]
                else:
                    job.checkpoint("separating", "참조곡 악기 트랙 준비 중")
                    ref_stems = (uploaded_stems(reference, ref_files) if ref_files else
                                 separated_stems(reference, backend, str(bundle.device), job.checkpoint))
            result = transform(audio, spec, bundle, clip.genre, before=before, stems=prepared,
                               reference=reference, ref_stems=ref_stems, checkpoint=job.checkpoint)
            result.report["source_hash"] = clip.source_hash
            result.report["preview"] = prescores
            return dict(result=result, prepared=prepared, prep_key=prep_key, xai={},
                        ref_prep_key=ref_prep_key, ref_stems=ref_stems)

        editor._start(key, "transfer", render, timeout)
    if active:
        return show_result(latest, bundle, timeout, busy)
    return None
