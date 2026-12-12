"""Run with streamlit run apps/fma_edit_listening.py -- --experiment runs/listening."""

import argparse
from hashlib import sha256
from pathlib import Path

import streamlit as st

from music_popularity.fma.editing.listening import prepare, save, schedule
from music_popularity.fma.gui.ab_player import render_player


def ratings(side):
    st.subheader(f"{side}안")
    scores = {}
    for key, label in (("intent", "목표 달성"), ("preservation", "원곡 보존"), ("naturalness", "자연스러움")):
        scores[key] = st.radio(f"{side}안 · {label}", [1, 2, 3, 4, 5], index=None, horizontal=True)
    scores["artifacts"] = st.multiselect(f"{side}안에서 들린 문제 (선택)",
                                         ["잡음", "보컬 누출", "어택 손실", "박자 이탈", "기타"])
    return scores


def response_form(key):
    with st.form(key):
        st.caption("원곡과 비교해 각각 평가하세요. 1점은 매우 낮음, 5점은 매우 높음입니다.")
        left, right = st.columns(2)
        with left:
            a = ratings("A")
        with right:
            b = ratings("B")
        choice = st.radio("작업에 가져가고 싶은 버전", ["A안", "B안", "차이 없음", "둘 다 부적합"],
                          index=None, horizontal=True)
        note = st.text_input("들린 차이와 시간 위치 (선택)", max_chars=500)
        if st.form_submit_button("응답 저장하고 다음 곡 듣기", type="primary"):
            if not choice or None in a.values() or None in b.values():
                st.warning("두 버전의 점수와 선호를 모두 선택하세요.")
            else:
                return dict(ratings={"A": a, "B": b}, preference=choice, note=note)


def listen(root, code):
    trials = schedule(root, code)
    participant = sha256(code.encode("utf-8")).hexdigest()
    out = root / "responses" / participant
    for index, trial in enumerate(trials, 1):
        path = out / f"{index:03d}.json"
        if path.exists():
            continue
        key = f"{participant}-{index}"
        if st.session_state.get("item_key") != key:
            st.session_state.item = prepare(trial)
            st.session_state.item_key = key
        tracks, report = st.session_state.item
        if report["automatic_tie"]:
            answer = dict(preference="차이 없음", ratings=None, note="")
        else:
            st.progress((index - 1) / len(trials), text=f"{index} / {len(trials)}")
            st.subheader(report["goal"])
            if report["protect"]:
                st.text("지킬 요소 · " + report["protect"])
            render_player(tracks, report["start"], report["end"], key=key)
            answer = response_form(key)
            if answer is None:
                return
        try:
            save(path, dict(**report, **answer, participant=participant, trial=index))
        except FileExistsError:
            st.warning("이 문항의 응답이 다른 창에 이미 저장되었습니다.")
        st.session_state.pop("item", None)
        st.session_state.pop("item_key", None)
        st.rerun()
    st.success("모든 응답을 저장했습니다. 참여해 주셔서 감사합니다.")


def main(root):
    st.set_page_config(page_title="음원 청취 평가")
    st.title("음원 청취 평가")
    if root is None or not root.is_dir():
        st.error("실행할 때 --experiment 인자로 실험 폴더를 지정하세요.")
        return
    if "participant_code" not in st.session_state:
        with st.form("start"):
            code = st.text_input("참여 코드", max_chars=32)
            if not st.form_submit_button("청취 시작"):
                return
            try:
                schedule(root, code.strip())
            except (ValueError, OSError) as exc:
                st.error(str(exc))
                return
            st.session_state.participant_code = code.strip()
            st.rerun()
    try:
        listen(root, st.session_state.participant_code)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        st.error(f"실험 파일과 응답 저장 경로를 확인하세요. {exc}")
    if st.button("참여자 변경"):
        st.session_state.clear()
        st.rerun()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path)
    main(parser.parse_args().experiment)
