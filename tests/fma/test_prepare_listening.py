from copy import deepcopy
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from music_popularity.fma.common import file_hash, load_json, write_json
from music_popularity.fma.editing.compare import pcm_hash
from music_popularity.fma.editing.listening import FILES, prepare, schedule
from music_popularity.fma.editing.render import Effect, apply_effect
from music_popularity.fma.editing.source import Audio
from scripts.prepare_fma_listening import prepare as prepare_runs


def test_prepare_paired_trials_and_count_exclusions(tmp_path):
    rate = 16000
    t = np.arange(rate * 29) / rate
    wave = .1 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 4800 * t))
    audio = Audio(wave[:, None], rate)
    path = tmp_path / "private-title.wav"
    path.write_bytes(audio.wav())
    manifest = tmp_path / "manifest.parquet"
    ids = list(range(870001, 870009))
    pd.DataFrame(dict(track_id=ids, artist_id=780003, genre="Pop", audio_path=str(path),
                      source_hash=file_hash(path), split="validation", license="CC BY")).to_parquet(manifest)
    left, right, output = [tmp_path / name for name in ("left", "right", "out")]
    for folder, method in ((left, "fixed"), (right, "manual")):
        write_json(folder / "summary.json", dict(method=method, model="fusion", model_hash="model",
                                                  split="validation", manifest_hash=file_hash(manifest)))

    def record(track_id, frequency, start):
        effect = Effect("shelf", -1.5, frequency)
        report = dict(
            source_hash=file_hash(path), source_pcm=pcm_hash(audio), baseline_pcm=pcm_hash(audio),
            rate=rate, start_frame=0, frames=len(t), channels=1, genre="Pop", model_id="fusion",
            model_hash="model", preprocess_hash="pipeline", ramp_ms=30,
            request=dict(target="mix", goal="high", start=start, end=9, direction=0, protect_vocals=False),
            variants=[dict(effect=asdict(effect)), dict(effect=asdict(Effect("shelf", 1.5, 3000)))],
            raw_pcm=[pcm_hash(audio), pcm_hash(apply_effect(audio, effect, start, 9))],
        )
        return dict(track_id=track_id, artist_id=780003, genre="Pop", goal="high",
                    status="completed", comparison=report)

    first = [record(track_id, 4500, 1) for track_id in ids]
    second = deepcopy(first[:-1])
    second[0] = record(ids[0], 3350, 3)
    second[2]["goal"] = second[2]["comparison"]["request"]["goal"] = "low_mid"
    second[3]["comparison"]["variants"][0]["effect"]["gain_db"] = 1.5
    second[4]["comparison"]["model_hash"] = "other"
    second[5]["comparison"]["raw_pcm"][1] = "invalid"
    second[6]["status"] = "no_observation"
    write_json(left / "tracks.json", first)
    write_json(right / "tracks.json", second[::-1])
    summary = prepare_runs(left, right, output, manifest)
    assert summary == load_json(output / "summary.json")
    assert (summary["prepared"], summary["automatic_ties"], summary["deferred"]) == (1, 1, 6)
    assert summary["goal_mismatches"] == {"high/low_mid": 1}
    assert summary["reasons"] == dict(missing=1, model_mismatch=1, goal_mismatch=1,
                                      direction_mismatch=1, render_failed=1, incomplete=1)
    trial, = [trial for trial in schedule(output, "blind") if trial.kind == "main"]
    assert {p.name for p in trial.folder.iterdir()} == {*FILES, "manifest.json"}
    meta = load_json(trial.folder / "manifest.json")
    assert meta == dict(methods={"A": "fixed", "B": "manual"}, artist_group="group-001",
                        start=1, end=9, goal="고역의 밝기 줄이기")
    _, response = prepare(trial)
    assert not response["automatic_tie"]
    assert file_hash(path) == first[0]["comparison"]["source_hash"]
    with pytest.raises(FileExistsError):
        prepare_runs(left, right, output, manifest)
