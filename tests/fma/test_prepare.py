import json

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from music_popularity.fma.data.manifest import audit_feature_header, prepare


OFFICIAL_DIMENSIONS = {
    "chroma_cens": 12, "chroma_cqt": 12, "chroma_stft": 12, "mfcc": 20,
    "rmse": 1, "spectral_bandwidth": 1, "spectral_centroid": 1,
    "spectral_contrast": 7, "spectral_rolloff": 1, "tonnetz": 6, "zcr": 1,
}


def write_features(path):
    columns = pd.MultiIndex.from_tuples([
        (name, statistic, f"{index + 1:02d}")
        for name, dimensions in OFFICIAL_DIMENSIONS.items()
        for statistic in ("mean", "std", "skew", "kurtosis", "median", "min", "max")
        for index in range(dimensions)
    ], names=["feature", "statistics", "number"])
    frame = pd.DataFrame(np.zeros((1, len(columns))), index=pd.Index([1], name="track_id"), columns=columns)
    frame.to_csv(path)
    return frame


def test_official_multiheader_is_audited_before_model_schema(tmp_path):
    path = tmp_path / "features.csv"
    frame = write_features(path)
    info = audit_feature_header(path)
    assert info["columns"] == 518
    assert set(info["groups"]) == set(OFFICIAL_DIMENSIONS)
    assert len(info["header"]) == 518
    frame.iloc[:, :-1].to_csv(path)
    with pytest.raises(ValueError, match="518"):
        audit_feature_header(path)
    # Keeping 518 columns and 11 groups is insufficient if a family is wrong.
    frame.rename(columns={"rmse": "rms"}, level=0).to_csv(path)
    with pytest.raises(ValueError, match="schema"):
        audit_feature_header(path)


def test_small_subset_zero_target_and_crosssplit_leakage_policy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    meta, audio = tmp_path / "metadata", tmp_path / "audio/000"
    meta.mkdir()
    audio.mkdir(parents=True)
    write_features(meta / "features.csv")
    # 2/5 share PCM across splits (both excluded); 1/11 share PCM in train
    # (minimum ID kept); 7/8 share an artist across splits (both excluded).
    definitions = [
        (1, "small", "training", 0, 1, 1, 110),
        (2, "medium", "validation", 100, 2, 2, 220),
        (3, "medium", "test", 200, 3, 3, 330),
        (4, "large", "training", 300, 4, 4, 440),
        (5, "small", "training", 400, 5, 5, 220),
        (6, "medium", "validation", 500, 6, 6, 550),
        (7, "small", "training", 600, 99, 7, 660),
        (8, "medium", "test", 700, 99, 8, 770),
        (9, "small", "training", 800, 0, 9, 880),
        (10, "medium", "test", 900, 0, 10, 990),
        (11, "medium", "training", 1000, 11, 11, 110),
        (12, "medium", "test", -1, 12, 12, 1200),
        (13, "medium", "training", 1200, 13, 99, 1300),
        (14, "medium", "validation", 1300, 14, 99, 1400),
    ]
    t = np.arange(661500) / 22050
    rows = []
    for track_id, subset, split, listens, artist, album, frequency in definitions:
        wave = (0.1 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
        sf.write(audio / f"{track_id:06d}.wav", wave, 22050, subtype="FLOAT")
        rows.append([subset, split, listens, "TestGenre", artist, album, "synthetic"])
    columns = pd.MultiIndex.from_tuples([
        ("set", "subset"), ("set", "split"), ("track", "listens"),
        ("track", "genre_top"), ("artist", "id"), ("album", "id"), ("track", "license")])
    pd.DataFrame(rows, index=pd.Index([item[0] for item in definitions], name="track_id"),
                 columns=columns).to_csv(meta / "tracks.csv")
    config = tmp_path / "data.toml"
    config.write_text(f'metadata_dir="{meta.as_posix()}"\naudio_dir="{audio.parent.as_posix()}"\nsource="synthetic"\n', encoding="utf-8")
    destination = prepare(config, "audited")
    manifest = pd.read_parquet(destination / "manifest.parquet")
    assert set(manifest.track_id) == {1, 3, 6, 9, 10}
    assert manifest.loc[manifest.track_id == 1, "log_listens"].item() == 0
    assert set(manifest.split) == {"training", "validation", "test"}
    excluded = pd.read_csv(destination / "exclusions.csv").set_index("track_id")["reason"].to_dict()
    assert excluded[2] == excluded[5] == excluded[11] == "duplicate_audio"
    assert excluded[7] == excluded[8] == "cross_split_artist_id"
    assert excluded[13] == excluded[14] == "cross_split_album_id"
    assert excluded[12] == "invalid_target"
    assert 4 not in excluded
    provenance = json.loads((destination / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["official_features"]["columns"] == 518
    assert provenance["source"] == "synthetic"

    # Parallel execution must preserve the exact cohort and exclusion policy.
    config.write_text(config.read_text(encoding="utf-8") + "workers=4\n", encoding="utf-8")
    parallel = prepare(config, "audited-parallel")
    pd.testing.assert_frame_equal(manifest, pd.read_parquet(parallel / "manifest.parquet"))
    pd.testing.assert_frame_equal(pd.read_csv(destination / "exclusions.csv"),
                                  pd.read_csv(parallel / "exclusions.csv"))
    assert {"source_sample_rate", "rms", "clipping_ratio", "silence_ratio"}.issubset(manifest.columns)
    assert (manifest.source_sample_rate == 22050).all()
    assert np.isfinite(manifest[["rms", "clipping_ratio", "silence_ratio"]]).all().all()


@pytest.mark.parametrize("workers", [0, -1, 33, 1.5, True])
def test_invalid_workers_fail_before_reading_data(tmp_path, workers):
    config = tmp_path / "data.toml"
    value = str(workers).lower()
    config.write_text(f"workers={value}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="workers"):
        prepare(config, "invalid-workers")
