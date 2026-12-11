import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from streamlit.testing.v1 import AppTest


APP = Path(__file__).resolve().parents[1] / "apps" / "data_explorer" / "app.py"


def test_uploaded_dataset_filter_and_outlier_bounds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP)).run(timeout=60)
    csv = b"track_id,genre,popularity\n1,Rock,1\n2,Rock,2\n3,Rock,3\n4,Rock,4\n5,Rock,99\n6,Jazz,99\n"
    app.file_uploader[0].upload("tracks.csv", csv).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert table["track_id"].tolist() == [5] and table.iloc[0]["상한"] == 7
    app.multiselect[0].select("Jazz").run()
    assert [item.value for item in app.metric] == ["1", "99.00", "0"]
    assert not app.dataframe
    app.toggle[0].set_value(False).run()
    assert app.dataframe[0].value["track_id"].tolist() == [6]


def test_standalone_audio_uses_same_valid_frames_as_player(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(str(APP)).run(timeout=60)
    app.radio[0].set_value("음원 한 곡").run()
    buffer = io.BytesIO()
    rate = 22050
    tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate) * 0.3
    sf.write(buffer, tone, rate, format="WAV")
    app.file_uploader[0].upload("tone.wav", buffer.getvalue()).run(timeout=60)
    assert not app.exception and not app.error and len(app.get("audio")) == 1
    chart = json.loads(app.get("plotly_chart")[0].proto.spec)
    waveform, _, mel = chart["data"]
    assert waveform["x"] == mel["x"]
    assert mel["z"]["shape"] == "128, 44"
    app.file_uploader[0].clear().run()
    app.file_uploader[0].upload("broken.wav", b"broken").run()
    assert app.error and not app.get("audio")
