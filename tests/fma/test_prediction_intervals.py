import json

import pytest

from music_popularity.fma.inference.intervals import (
    artist_balanced_radius, bundle_signature, load_interval_profile, prediction_interval,
)


def test_prolific_artist_does_not_dominate_calibration():
    errors = [0.1] * 100 + [1.0, 2.0, 3.0]
    artists = [1] * 100 + [2, 3, 4]
    # Four calibration artists and one virtual artist, each with 20% mass.
    assert artist_balanced_radius(errors, artists, 0.50) == 2.0
    with pytest.raises(ValueError):
        artist_balanced_radius(errors, artists, 0.95)


def test_profile_is_bound_to_weights_and_genre_condition(tmp_path):
    manifest = {"files": {"model.pt": "frozen_model_hash"}}
    modes = {name: {"radius": radius, "evaluation": {"coverage": 0.9, "tracks": 100, "top_decile_coverage": 0.5}}
             for name, radius in (("known_genre", 0.4), ("unknown_genre", 1.1))}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"version": 1, "target_coverage": 0.9, "modes": modes,
                                "bundle_signature": bundle_signature(manifest)}), encoding="utf-8")
    profile = load_interval_profile(path, manifest)
    known = prediction_interval(profile, 1, 1)
    unknown = prediction_interval(profile, 1, 0)
    assert unknown["lower"] == 0 and unknown["upper"] > known["upper"]
    with pytest.raises(ValueError, match="번들"):
        load_interval_profile(path, {"files": {"model.pt": "other_model_hash"}})
