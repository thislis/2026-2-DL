import json
from pathlib import Path

import numpy as np
import pytest

from music_popularity.fma.editing.listening import schedule, save
from music_popularity.fma.editing.source import Audio


def test_schedule_balances_the_twelve_main_trials(tmp_path):
    for i in range(12):
        folder = tmp_path / str(i)
        folder.mkdir()
        for name in ("original.wav", "A.wav", "B.wav"):
            (folder / name).touch()
    trials = schedule(tmp_path, "listener-one")
    assert len(trials) == 14
    assert trials == schedule(tmp_path, "listener-one")
    assert trials != schedule(tmp_path, "listener-two")
    assert sum(t.sides == (1, 2) and t.kind == "main" for t in trials) == 6
    repeat = next(t for t in trials if t.kind == "repeat")
    original = next(t for t in trials if t.kind == "main" and t.folder == repeat.folder)
    assert trials.index(original) + 1 < trials.index(repeat)


def test_blind_listening_saves_balanced_controls_and_resumes(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    folder = tmp_path / "private-track-name"
    folder.mkdir()
    time = np.arange(16000) / 16000
    for name, freq in (("original", 200), ("A", 320), ("B", 440)):
        signal = .1 * np.sin(2 * np.pi * freq * time)
        (folder / f"{name}.wav").write_bytes(Audio(signal[:, None], 16000).wav())
    manifest = dict(goal="더 선명하게", methods={"A": "private-eq", "B": "private-style"})
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    script = Path(__file__).resolve().parents[2] / "apps/fma_edit_listening.py"
    monkeypatch.setattr("sys.argv", [str(script), "--experiment", str(tmp_path)])

    def start():
        app = AppTest.from_file(str(script)).run(timeout=15)
        app.text_input[0].set_value("user-23")
        app.button[0].click().run(timeout=15)
        assert not app.exception
        return app

    app = start()
    for element in (*app.subheader, *app.caption, *app.markdown, *app.get("iframe")):
        assert "private-" not in str(element.proto)
    app.button[0].click().run()
    assert app.warning and not (tmp_path / "responses").exists()
    for index in range(3):
        if index == 1:
            app = start()
        assert app.subheader[0].value == manifest["goal"]
        for radio in app.radio[:6]:
            radio.set_value(4)
        app.radio[-1].set_value("A안")
        app.button[0].click().run()
        assert not app.exception
    assert app.success
    files = sorted((tmp_path / "responses").glob("*/*.json"))
    assert len(files) == 3
    rows = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    mappings = {row["kind"]: row["mapping"] for row in rows}
    assert mappings["main"]["A"] == mappings["repeat"]["B"]
    assert mappings["identity"]["A"] == mappings["identity"]["B"]
    assert rows[0]["ratings"]["A"]["intent"] == 4
    assert rows[0]["preference"] == "A안"
    with pytest.raises(FileExistsError):
        save(files[0], {})
    with pytest.raises(ValueError):
        schedule(tmp_path, "../")
