import importlib
import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from music_popularity.fma.common import file_hash
from music_popularity.fma.data.extract import extract
from music_popularity.fma.preprocessing import normalize_mel, normalize_numeric, prepare_clip
from music_popularity.fma.preprocessing.audio import decode_audio
from music_popularity.fma.preprocessing.schema import feature_schema


def write_tone(path, amplitude=0.1, duration=30.0, frequency=220.0):
    t = np.arange(round(22050 * duration), dtype=np.float64) / 22050
    waveform = amplitude * (np.sin(2 * np.pi * frequency * t)
                            + 0.2 * np.sin(2 * np.pi * (2 * frequency + 3) * t))
    waveform *= 0.8 + 0.2 * np.sin(2 * np.pi * 1.7 * t)
    sf.write(path, waveform.astype(np.float32), 22050, subtype="FLOAT")
    return path


def dataset_with_rows(tmp_path, name, rows):
    destination = tmp_path / "data" / "processed" / name
    destination.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(destination / "manifest.parquet", index=False)
    return destination


def test_real_audio_t148_cache_online_precision_and_corruption(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    audio = write_tone(tmp_path / "music.wav")
    processed = dataset_with_rows(tmp_path, "real-tone", [
        dict(track_id=1, split="training", genre="Tone", audio_path=str(audio), source_hash=file_hash(audio), valid_samples=661500)
    ])
    config = tmp_path / "features.toml"
    config.write_text("", encoding="utf-8")
    extract("real-tone", config)
    schema = json.loads((processed / "feature_schema.json").read_text(encoding="utf-8"))
    numeric = pd.read_parquet(processed / "acoustic.parquet").iloc[0].to_numpy()
    with np.load(processed / "stats.npz", allow_pickle=False) as values:
        stats = {key: values[key] for key in values.files}
    with np.load(processed / "mel-cache/1.npz", allow_pickle=False) as cached:
        mel, mask = cached["mel"], cached["valid_frame_mask"]
    clip = prepare_clip(audio, segment_start=0, genre="Tone", stats=stats, genre_vocab={"UNK": 0, "Tone": 1})
    assert len(schema["names"]) == 148
    assert sorted(i for group in schema["groups"].values() for i in group) == list(range(148))
    assert clip.x_raw.shape == (148,) and np.isfinite(clip.x_raw).all()
    assert mel.shape == (128, 1292) and mel.dtype == np.float16
    assert clip.mel.shape == (1, 128, 1292)
    np.testing.assert_array_equal(clip.x_raw, numeric)
    np.testing.assert_array_equal(clip.x_num, normalize_numeric(numeric, stats))
    np.testing.assert_array_equal(clip.mel, normalize_mel(mel, stats))
    np.testing.assert_array_equal(clip.valid_frame_mask, mask)
    assert clip.genre_id == 1 and clip.valid_samples == 661500
    assert not np.array_equal(clip.baseline_mel, np.zeros_like(clip.baseline_mel))
    marker = (processed / "features-complete.json").read_bytes()
    extract("real-tone", config)
    assert (processed / "features-complete.json").read_bytes() == marker
    # Completed caches must not silently accept a changed representation.
    with (processed / "mel-cache/1.npz").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        extract("real-tone", config)
    # An interrupted extraction may resume partial files, but must validate
    # their finite values and masks before republishing a completed dataset.
    (processed / "features-complete.json").unlink()
    partial = next((processed / "feature-work").glob("*/1.npz"))
    with np.load(partial, allow_pickle=False) as saved:
        values = {key: saved[key] for key in saved.files}
    values["mel"][0, 0] = np.nan
    np.savez_compressed(partial, **values)
    with pytest.raises(ValueError, match="캐시"):
        extract("real-tone", config)


def test_training_statistics_ignore_changed_holdout_values_and_genres(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    module = importlib.import_module("music_popularity.fma.data.extract")
    # The extractor is controlled here to isolate the fit scope from DSP. The
    # preceding test covers the real waveform -> T148/Mel -> online path.
    def fake_decode(path, config, segment_start):
        value = float(path.rsplit("-", 1)[-1])
        return np.full(661500, value, dtype=np.float32), 661500, 0, "fixture", {}
    monkeypatch.setattr(module, "decode_audio", fake_decode)
    monkeypatch.setattr(module, "file_hash", lambda path: "fixture" if str(path).startswith("value-") else file_hash(path))
    monkeypatch.setattr(module, "extract_acoustic", lambda waveform, valid, config: np.full(148, waveform[0], np.float32))
    monkeypatch.setattr(module, "log_mel", lambda waveform, config: np.full((128, 1292), waveform[0], np.float16))
    config = tmp_path / "features.toml"
    config.write_text("", encoding="utf-8")
    snapshots = []
    for name, holdout in (("first", 10), ("changed", 1000)):
        rows = [dict(track_id=i + 1, split=split, genre=genre, audio_path=f"value-{value}", source_hash="fixture", valid_samples=661500)
                for i, (split, genre, value) in enumerate([
                    ("training", "TrainA", 1), ("training", "TrainB", 3),
                    ("validation", "OnlyValidation", holdout), ("test", "OnlyTest", holdout * 2)])]
        folder = dataset_with_rows(tmp_path, name, rows)
        extract(name, config)
        with np.load(folder / "stats.npz", allow_pickle=False) as stats:
            snapshots.append({key: stats[key] for key in stats.files})
        vocab = json.loads((folder / "genre_vocab.json").read_text(encoding="utf-8"))
        assert set(vocab) == {"UNK", "TrainA", "TrainB"}
    for key in snapshots[0]:
        np.testing.assert_array_equal(snapshots[0][key], snapshots[1][key])
    np.testing.assert_array_equal(snapshots[0]["numeric_mean"], np.full(148, 2.0))
    np.testing.assert_array_equal(snapshots[0]["numeric_std"], np.ones(148))
    np.testing.assert_array_equal(snapshots[0]["mel_mean"], np.full(128, 2.0))


def test_audio_length_crop_padding_and_invalid_segments(tmp_path):
    short = write_tone(tmp_path / "short.wav", duration=28.9)
    with pytest.raises(ValueError, match="길이"):
        decode_audio(short)
    padded = write_tone(tmp_path / "padded.wav", duration=29.0)
    waveform, valid, start, _, _ = decode_audio(padded)
    assert waveform.shape == (661500,) and valid == 29 * 22050 and start == 0
    assert not waveform[valid:].any()
    long = write_tone(tmp_path / "long.wav", duration=32.0)
    _, _, start, _, _ = decode_audio(long)
    assert start == 1.0
    for invalid in (-1, 4, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="구간"):
            decode_audio(long, segment_start=invalid)
    with pytest.raises(ValueError, match="디코딩"):
        decode_audio(b"this is not an audio file")


def test_schema_rejects_unversioned_resolution_and_misspelled_settings():
    with pytest.raises(ValueError, match="schema"):
        feature_schema({"n_mels": 64})
    with pytest.raises(ValueError, match="알 수 없는"):
        feature_schema({"hop_lenght": 512})
