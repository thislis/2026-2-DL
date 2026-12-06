import numpy as np
import pytest

torch = pytest.importorskip("torch")

from music_popularity.fma.models import build_model
from music_popularity.fma.models.trees import tree_input


def small_config(kind, **extra):
    return dict(kind=kind, channels=[2, 4, 4, 4], d_token=8, n_heads=2,
                n_blocks=1, dropout=0.0, **extra)


@pytest.mark.parametrize("kind", ["ft", "cnn", "fusion"])
def test_model_batch_shapes_gradients_and_roundtrip(kind):
    torch.manual_seed(7)
    torch.set_num_threads(1)
    model = build_model(small_config(kind), 3).eval()
    mel = torch.randn(2, 1, 128, 32, requires_grad=True)
    numeric = torch.randn(2, 148, requires_grad=True)
    genre = torch.tensor([0, 2])
    mask = torch.ones(2, 32, dtype=torch.bool)
    mask[1, 24:] = False
    output = model(mel, numeric, genre, mask)
    assert output.shape == (2,)
    output.sum().backward()
    if kind != "ft":
        assert torch.isfinite(mel.grad).all()
        assert mel.grad[1, :, :, 24:].count_nonzero() == 0
        modified = mel.detach().clone()
        modified[1, :, :, 24:] = 1e5
        torch.testing.assert_close(model(modified, numeric, genre, mask), output)
    if kind != "cnn":
        assert torch.isfinite(numeric.grad).all()
    reloaded = build_model(small_config(kind), 3).eval()
    reloaded.load_state_dict(model.state_dict())
    torch.testing.assert_close(reloaded(mel, numeric, genre, mask), output)


def test_fusion_encoder_warmstart_and_frozen_batchnorm():
    cnn = build_model(small_config("cnn"), 2)
    ft = build_model(small_config("ft"), 2)
    fusion = build_model(small_config("fusion"), 2)
    fusion.audio_encoder.load_state_dict(cnn.audio_encoder.state_dict())
    fusion.tabular_encoder.load_state_dict(ft.tabular_encoder.state_dict())
    fusion.train()
    for encoder in (fusion.audio_encoder, fusion.tabular_encoder):
        encoder.requires_grad_(False)
        encoder.eval()
    before = {name: value.clone() for name, value in fusion.audio_encoder.named_buffers()}
    loss = fusion(torch.randn(2, 1, 128, 32), torch.randn(2, 148), torch.tensor([0, 1]),
                  torch.ones(2, 32, dtype=torch.bool)).sum()
    loss.backward()
    for name, value in fusion.audio_encoder.named_buffers():
        torch.testing.assert_close(value, before[name])
    assert all(p.grad is None for p in fusion.audio_encoder.parameters())
    assert any(p.grad is not None for p in fusion.head.parameters())


def test_tree_input_schema_and_unknown_configuration():
    data = tree_input(np.array([[2., 3.], [4., 5.]]), np.array([0, 2]), 3)
    np.testing.assert_array_equal(data[:, 2:], [[1, 0, 0], [0, 0, 1]])
    with pytest.raises(ValueError, match="vocabulary"):
        tree_input([[1.]], [3], 3)
    with pytest.raises(ValueError, match="Unknown"):
        build_model({"kind": "cnn", "typo": 1}, 3)
    with pytest.raises(ValueError, match="divisible"):
        build_model({"kind": "ft", "d_token": 9, "n_heads": 2}, 3)
