"""Run from the repository root with streamlit run apps/data_explorer/app.py."""

import streamlit as st

from audio_inspector import upload_audio
from dataset_inspector import inspect_dataset


st.set_page_config(page_title="음악 데이터 탐색기", page_icon="🎧")
st.title("음악 데이터 탐색기")
page = st.radio("분석 대상", ["데이터셋", "음원 한 곡"], horizontal=True)
if page == "데이터셋":
    inspect_dataset()
else:
    upload_audio()
