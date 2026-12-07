import numpy as np
import pandas as pd
import pytest
import torch

from music_popularity.fma.common import file_hash, object_hash, write_json
from music_popularity.fma.contracts import PreparedClip
from music_popularity.fma.preprocessing.schema import feature_schema, settings
from music_popularity.fma.similar_tracks import SimilarTrackIndex, neighbor_protocol
from music_popularity.fma.stanine import StanineModel, fit_label_spec
from music_popularity.fma.stanine_inference import (
    METHODS, PREPROCESSING, explain_clip, export_bundle, load_bundle, predict_clip,
)


@pytest.mark.parametrize("variant", ["audio", "neighbors"])
def test_portable_stanine_with_conditional_explanations(tmp_path, variant):
    rng = np.random.default_rng(17)
    data, refs, run = (tmp_path / name for name in ("data", "neighbors", "trained"))
    for path in (data, refs, run):
        path.mkdir()
    preprocess = settings()
    schema = feature_schema(preprocess)
    write_json(data / "preprocess.json", {**preprocess, "schema_version": 1, "feature_hash": schema["hash"]})
    write_json(data / "feature_schema.json", schema)
    write_json(data / "genre_vocab.json", {"UNK": 0, "Rock": 1})
    np.savez(data / "stats.npz", numeric_median=np.zeros(148), numeric_mean=np.zeros(148),
             numeric_std=np.ones(148), mel_mean=np.zeros(128), mel_std=np.ones(128))
    tracks = np.arange(1, 65)
    counts = tracks * 80
    genres = np.ones(len(tracks), dtype=int)
    numeric = rng.normal(size=(len(tracks), 148)).astype(np.float32)
    frame = pd.DataFrame({"track_id": tracks, "artist_id": (tracks + 1) // 2, "split": "training",
                          "genre": "Rock", "log_listens": np.log1p(counts), "listens": counts,
                          "source_hash": [f"{i:064x}" for i in tracks], "audio_hash": [f"{i+200:064x}" for i in tracks]})
    frame.to_parquet(data / "manifest.parquet", index=False)
    pd.DataFrame(numeric, columns=schema["names"], index=pd.Index(tracks, name="track_id")).to_parquet(
        data / "acoustic.parquet")
    digest = file_hash(data / "manifest.parquet")
    labels = fit_label_spec(counts, tracks, digest)
    write_json(tmp_path / "label-spec.json", labels)
    arch = {"channels": [2, 2, 2, 2], "d_token": 8, "n_blocks": 1, "n_heads": 2, "head_dim": 8}
    config = {"seed": 42, "variant": variant, "architecture": arch, "n_genres": 2,
              "cutoffs": labels["cutoffs"], "dataset_sha256": digest,
              "label_spec_sha256": object_hash(labels),
              "preprocessing_sha256": {name: file_hash(data / name) for name in PREPROCESSING}}
    if variant == "neighbors":
        lookup = SimilarTrackIndex(frame, numeric, genres)
        features = lookup.query(numeric, genres, frame.artist_id, tracks)
        features.to_parquet(refs / "features.parquet", index=False)
        protocol = neighbor_protocol(data)
        protocol["feature_hash"] = file_hash(refs / "features.parquet")
        write_json(refs / "protocol.json", protocol)
        config.update(reference_protocol_hash=protocol["protocol_hash"], neighbor_features_sha256=protocol["feature_hash"])
    write_json(run / "config.json", config)
    torch.manual_seed(42)
    model = StanineModel(2, variant, **arch).eval()
    torch.save(model.state_dict(), run / "model.pt")
    bundle_path = export_bundle(run, tmp_path / "portable", data, refs)
    assert export_bundle(run, bundle_path, data, refs) == bundle_path
    # Perform inference after moving all the training-side inputs away.
    for original in (data, refs, run):
        original.rename(tmp_path / (original.name + "-archived"))
    bundle = load_bundle(bundle_path)
    mel = rng.normal(size=(1, 128, 16)).astype(np.float32)
    clip = PreparedClip(np.zeros(16), 22050, frame.source_hash[0], frame.audio_hash[0], 0., 16, mel,
                        np.zeros_like(mel), numeric[0], numeric[0], 1, "Rock", np.ones(16, dtype=bool))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        pred = predict_clip(bundle, clip)
        assert sum(pred["probabilities"]) == pytest.approx(1)
        assert pred["expected_grade"] == pytest.approx(np.dot(pred["probabilities"], np.arange(1, 10)))
        if variant == "neighbors":
            neighbors = pred["neighbors"]
            assert neighbors["catalogue_track_id"] == 1 and neighbors["excluded_artist_id"] == 1
            assert {1, 2}.isdisjoint(neighbors["neighbor_ids"])
            assert neighbors["neighbor_ids"] == features.iloc[0].neighbor_ids
        result = explain_clip(bundle, clip, METHODS, {"permutations": 1, "max_background": 2,
                                                      "ig_steps": 4, "ig_max_steps": 4})
        assert result["status"] == "completed", result["methods"]
        for method in METHODS:
            explanation = result["methods"][method]
            assert explanation["output_value"] == pytest.approx(pred["expected_grade"], abs=1e-5)
            assert explanation.get("target_unit", explanation["unit"]) == "expected_grade"
        assert ("similar_tracks" in result["methods"]["group-shap"]["group_names"]) == (variant == "neighbors")
    finally:
        torch.set_num_threads(old_threads)
