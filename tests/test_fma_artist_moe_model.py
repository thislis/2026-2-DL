import pytest

torch = pytest.importorskip("torch")

from music_popularity.fma.models.artist_moe import (
    ArtistMoE, compare_edits, explain_inputs, regression_loss,
)


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def small_model(head="moe", history_dim=0):
    torch.manual_seed(42)
    return ArtistMoE(3, head=head, history_dim=history_dim, channels=(2, 4, 4, 4),
                     d_token=8, n_heads=2, n_blocks=1, head_dim=8)


def batch():
    return {"mel": torch.randn(3, 1, 128, 16), "x_num": torch.randn(3, 148),
            "valid_frame_mask": torch.ones(3, 16, dtype=torch.bool)}


@pytest.mark.parametrize("head", ["single", "aux", "moe"])
def test_output_and_losses_are_per_track(head):
    model = small_model(head).eval()
    data = batch()
    genre = torch.tensor([0, 1, 2])
    output = model(**data, genre_id=genre)
    cached = model.forward_from_embeddings(
        model.audio_encoder(data["mel"], data["valid_frame_mask"]), data["x_num"], genre
    )
    torch.testing.assert_close(cached["prediction"], output["prediction"])
    assert output["prediction"].shape == (3,)
    assert (output["prediction"] >= 0).all()
    assert (output["gate_probs"] is None) == (head == "single")
    assert (output["experts"] is None) == (head != "moe")
    if head != "single":
        torch.testing.assert_close(output["gate_probs"].sum(1), torch.ones(3))
    if head == "moe":
        mixed = (output["gate_probs"] * output["experts"]).sum(1)
        torch.testing.assert_close(output["prediction"], mixed)
    losses = regression_loss(output, torch.tensor([50, 700, 3500]), torch.tensor([1, 5, 8]))
    assert all(x.shape == (3,) for x in losses.values())
    torch.testing.assert_close(losses["loss"], losses["regression"] +
                               0.2 * losses["gate"] + 0.2 * losses["expert"])
    losses["loss"].mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_stanine_boundaries_only_select_auxiliary_expert():
    experts = torch.tensor([[300., 1200., 5000.]]).expand(8, -1)
    logits = torch.tensor([[0.1, 0.3, 0.6]]).log().expand(8, -1)
    outputs = {"prediction": (experts * logits.softmax(1)).sum(1),
               "experts": experts, "gate_logits": logits}
    actual = torch.tensor([300., 300., 300., 1200., 1200., 1200., 5000., 5000.])
    losses = regression_loss(outputs, actual, torch.arange(1, 9))
    torch.testing.assert_close(losses["expert"], torch.zeros(8))
    torch.testing.assert_close(outputs["prediction"], torch.full((8,), 3390.))
    with pytest.raises(ValueError, match="grades"):
        regression_loss(outputs, actual, torch.arange(2, 10))


@pytest.mark.parametrize("objective", ["log_mse", "l1", "poisson", "tweedie"])
def test_count_losses_are_finite_with_zero_target(objective):
    counts = torch.tensor([1., 400., 1000.], requires_grad=True)
    outputs = {"prediction": counts, "gate_logits": None, "experts": None}
    terms = regression_loss(outputs, torch.tensor([0., 400., 9000.]),
                            torch.tensor([1, 2, 8]), objective=objective)
    assert terms["loss"][1].item() == pytest.approx(0, abs=1e-4)
    assert (terms["loss"][[0, 2]] > 0).all()
    terms["loss"].sum().backward()
    assert torch.isfinite(counts.grad).all()


def test_history_mask_ignores_missing_values_and_distinguishes_zero():
    model = small_model(history_dim=2).eval()
    history = torch.tensor([[float("nan"), 9.], [0., float("nan")], [2., 1.]])
    mask = torch.tensor([[0., 0.], [1., 0.], [1., 1.]])
    encoded = model.artist_encoder(history, mask)
    assert encoded.shape == (3, 16) and torch.isfinite(encoded).all()
    assert encoded[0].count_nonzero() == 0
    assert encoded[1].count_nonzero() > 0
    genre = torch.tensor([2, 1, 0])
    data = batch()
    missing = model(**data, genre_id=genre)
    masked = model(**data, genre_id=genre, history=history, history_mask=mask)
    torch.testing.assert_close(missing["prediction"][0], masked["prediction"][0])
    with pytest.raises(ValueError, match="history_mask"):
        model(**data, genre_id=genre, history=history)


def test_edit_effects_sum_to_prediction_delta_with_fixed_context():
    model = small_model(history_dim=2).train()
    original = batch()
    fixed = dict(genre_id=torch.tensor([1, 1, 2]), history=torch.randn(3, 2),
                 history_mask=torch.ones(3, 2))
    same = compare_edits(model, original, original, **fixed)
    assert model.training
    torch.testing.assert_close(same["prediction_delta"], torch.zeros(3))
    changed = compare_edits(model, original, batch(), **fixed)
    torch.testing.assert_close(changed["prediction_delta"],
                               changed["gate_effect"] + changed["expert_effect"],
                               rtol=1e-5, atol=1e-4)


def test_local_scores_exclude_padding_and_leave_frozen_encoder_unchanged():
    model = small_model(history_dim=2).train()
    model.audio_encoder.eval()
    with torch.inference_mode():
        data = batch()
        data["valid_frame_mask"][0, 12:] = False
        scores = explain_inputs(model, data, genre_id=torch.tensor([0, 2, 1]),
                                history=torch.ones(3, 2), history_mask=torch.ones(3, 2))
    assert model.training and not model.audio_encoder.training
    assert all(p.grad is None for p in model.parameters())
    assert scores["x_num"].shape == (3, 148) and scores["mel_bands"].shape == (3, 128)
    assert scores["mel_frames"][0, 12:].count_nonzero() == 0
    assert all(torch.isfinite(value).all() for value in scores.values())
