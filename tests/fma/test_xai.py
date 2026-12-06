from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from music_popularity.fma.models import build_model
from music_popularity.fma.models.trees import tree_input
from music_popularity.fma.xai import explain, supported_methods
from music_popularity.fma.xai.group_shap import grouped_shapley


def clip_fixture(n_features=148):
    rng = np.random.default_rng(4)
    mask = np.ones(32, dtype=bool)
    mask[24:] = False
    return SimpleNamespace(mel=rng.normal(size=(1, 128, 32)).astype(np.float32),
                           x_num=rng.normal(size=n_features).astype(np.float32), genre_id=1,
                           valid_frame_mask=mask,
                           baseline_mel=np.full((1, 128, 32), -1, dtype=np.float32))


class LinearAudio(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.003))

    def forward(self, mel, numeric, genre, mask):
        return (mel * mask[:, None, None, :]).sum((1, 2, 3)) * self.weight + numeric[:, 0]


def test_ig_linear_completeness_signed_and_inference_mode_recovery():
    model = LinearAudio().eval()
    clip = clip_fixture()
    with torch.inference_mode():
        result = explain(model, "cnn", clip, {}, ["ig"], {"ig_steps": 16, "ig_max_steps": 32})["ig"]
    assert result["status"] == "completed"
    expected = (clip.mel[0] - clip.baseline_mel[0]) * 0.003
    expected[:, ~clip.valid_frame_mask] = 0
    np.testing.assert_allclose(result["values"], expected, rtol=1e-5, atol=1e-7)
    assert abs(result["delta"]) < 1e-5
    assert result["converged"]
    assert (result["values"] > 0).any() and (result["values"] < 0).any()


def test_group_shap_exact_linear_values_and_nonlinear_endpoints():
    background = np.array([[0., 1., 2.], [2., 3., 4.]], dtype=np.float32)
    genres = np.array([0, 1])
    point = np.array([5., 6., 7.], dtype=np.float32)
    groups = {"first_pair": [0, 1], "last": [2]}
    def linear(x, g):
        return x @ np.array([1., 2., -3.]) + 4 * g
    result = grouped_shapley(linear, point, 1, background, genres, groups, permutations=3)
    expected = [(point[:2] - background.mean(0)[:2]) @ [1., 2.],
                -3 * (point[2] - background[:, 2].mean()), 4 * (1 - genres.mean())]
    np.testing.assert_allclose(result["values"], expected)
    assert result["delta"] == pytest.approx(0, abs=1e-8)
    nonlinear = grouped_shapley(lambda x, g: x[:, 0] * x[:, 2] + g * x[:, 1], point, 1,
                                background, genres, groups, permutations=2)
    assert nonlinear["delta"] == pytest.approx(0, abs=1e-8)
    with pytest.raises(ValueError, match="partition"):
        grouped_shapley(linear, point, 1, background, genres, {"bad": [0, 1]})


def test_gradcam_hooks_cleaned_and_supported_methods():
    torch.set_num_threads(1)
    model = build_model({"kind": "cnn", "channels": [2, 2, 2, 2], "dropout": 0.0}, 2).eval()
    clip = clip_fixture()
    initial_hooks = len(model.gradcam_layer._forward_hooks)
    for _ in range(2):
        result = explain(model, "cnn", clip, {}, ["gradcam"])["gradcam"]
        assert result["status"] == "completed", result
        assert result["values"].shape == (128, 32)
        assert (result["values"] >= 0).all()
        assert not result["values"][:, ~clip.valid_frame_mask].any()
        assert len(model.gradcam_layer._forward_hooks) == initial_hooks
    assert "tree-shap" not in supported_methods("fusion")
    bad = explain(model, "cnn", clip, {}, ["tree-shap"])["tree-shap"]
    assert bad["status"] == "failed"


def test_tree_shap_additivity_and_genre_aggregation():
    pytest.importorskip("shap")
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(7)
    x = rng.normal(size=(30, 4)).astype(np.float32)
    g = np.arange(30) % 3
    model = RandomForestRegressor(n_estimators=8, max_depth=3, random_state=7)
    model.fit(tree_input(x, g, 3), x[:, 0] + 2 * g)
    clip = clip_fixture(4)
    result = explain(model, "rf", clip,
                     {"x_num": x, "genre_id": g, "n_genres": 3,
                      "feature_names": ["a", "b", "c", "d"]}, ["tree-shap"])["tree-shap"]
    assert result["status"] == "completed", result
    assert result["values"].shape == (5,)
    assert result["feature_names"][-1] == "genre"
    assert result["base_value"] + result["values"].sum() == pytest.approx(result["output_value"], abs=1e-6)


def test_missing_silence_baseline_is_not_silently_zero():
    clip = clip_fixture()
    clip.baseline_mel = None
    result = explain(LinearAudio(), "cnn", clip, {}, ["ig"])["ig"]
    assert result["status"] == "failed"
    assert "silence" in result["error"]


def test_fusion_explanations_share_output_but_use_distinct_baselines():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    clip = clip_fixture()
    model = build_model({"kind": "fusion", "channels": [2, 2, 2, 2], "d_token": 8,
                         "n_heads": 2, "n_blocks": 1, "dropout": 0.0}, 2).eval()
    background = {"x_num": np.zeros((2, 148), dtype=np.float32), "genre_id": np.array([0, 1]),
                  "feature_groups": {"first": list(range(74)), "second": list(range(74, 148))}}
    result = explain(model, "fusion", clip, background, ["group-shap", "gradcam", "ig"],
                     {"permutations": 2, "ig_steps": 16, "ig_max_steps": 32})
    assert all(r["status"] == "completed" for r in result.values()), result
    outputs = [r["output_value"] for r in result.values()]
    np.testing.assert_allclose(outputs, outputs[0], rtol=1e-5, atol=1e-6)
    assert result["group-shap"]["converged"]
    assert result["group-shap"]["scope"] == "tabular_given_fixed_audio"
    assert result["ig"]["scope"] == "audio_given_fixed_tabular"
    assert np.isfinite(result["ig"]["delta"])


def test_deletion_controls_matched_area_and_randomization_preserves_model():
    from music_popularity.fma.xai.validation import deletion_controls, randomization_check
    torch.set_num_threads(1)
    clip = clip_fixture()
    model = build_model({"kind": "cnn", "channels": [2, 2, 2, 2], "dropout": 0.0}, 2).eval()
    attr = np.arange(128 * 32, dtype=float).reshape(128, 32) / 4096
    controls = deletion_controls(model, clip, {"values": attr}, "gradcam",
                                  {"mask_fractions": [0.1], "random_repeats": 2})
    rows = [row for row in controls["rows"] if row["status"] == "completed"]
    assert len(rows) == 2
    assert all(row["masked_cells"] == round(128 * 24 * 0.1) for row in rows)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    result = randomization_check(model, "cnn", clip, "gradcam", {"values": attr}, {})
    assert result["status"] == "completed"
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])


def aggregation_record(track, genre, values, method="tree-shap", **extra):
    names = ["a", "b", "genre"] if method == "tree-shap" else ["acoustic", "genre"]
    explanation = dict(status="completed", converged=True, values=values, feature_names=names,
                       background_hash="same-background", base_value=1.0,
                       output_value=1.0 + sum(values), feature_perturbation="interventional", **extra)
    return {"track_id": track, "genre": genre,
            "result": {"model_hash": "same-model", "methods": {method: explanation}}}


def test_shap_aggregation_distinguishes_signed_group_and_global_magnitude():
    from music_popularity.fma.xai.aggregate import aggregate
    records = [aggregation_record(1, "Rock", [1., -1., 2.]),
               aggregation_record(2, "Jazz", [-3., 1., -2.])]
    result = aggregate(records, {"names": ["a", "b"], "groups": {"acoustic": [0, 1]}})
    tables = result["tables"]
    global_features = tables["global_features"].set_index("feature")
    np.testing.assert_allclose(global_features.loc[["a", "b", "genre"], "mean_abs_shap"], [2., 1., 2.])
    group = tables["global_groups"].set_index("group").loc["acoustic"]
    assert group.total_mean_abs_shap == 3
    assert group.mean_abs_shap_per_feature == 1.5
    assert group.mean_abs_group_signed_sum == 1
    assert group.mean_group_signed_shap == -1
    local = tables["local_groups"].query("track_id == 1 and group == 'acoustic'").iloc[0]
    assert local.signed_shap == 0
    assert tables["genre_features"].exploratory_small_sample.all()
    assert result["metadata"]["n_tree_tracks"] == 2


def test_shap_aggregation_rejects_mixed_contexts_and_duplicate_tracks():
    from music_popularity.fma.xai.aggregate import aggregate
    schema = {"names": ["a", "b"], "groups": {"acoustic": [0, 1]}}
    first = aggregation_record(1, "Rock", [1., 2., 3.])
    second = aggregation_record(2, "Rock", [1., 2., 3.])
    second["result"]["methods"]["tree-shap"]["background_hash"] = "different-background"
    with pytest.raises(ValueError, match="contexts"):
        aggregate([first, second], schema)
    with pytest.raises(ValueError, match="Duplicate"):
        aggregate([first, first], schema)


def test_conditional_group_shap_is_not_merged_into_tree_global_summary():
    from music_popularity.fma.xai.aggregate import aggregate
    conditional = aggregation_record(1, "Rock", [2., 3.], "group-shap", scope="tabular_given_fixed_audio")
    failed = aggregation_record(2, "Rock", [1., 2., 3.])
    failed["result"]["methods"]["tree-shap"]["converged"] = False
    result = aggregate([conditional, failed], {"names": ["a", "b"], "groups": {"acoustic": [0, 1]}})
    assert result["tables"]["global_features"].empty
    assert len(result["tables"]["conditional_group_local"]) == 2
    assert not result["tables"]["diagnostics"].included_in_global.any()
    assert "additivity_check_not_passed" in set(result["tables"]["diagnostics"].reason)
