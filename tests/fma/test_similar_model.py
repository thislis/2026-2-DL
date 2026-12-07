import torch

from music_popularity.fma.similar_model import ResidualCountModel, neighbor_normalization, positive_target_mape


def test_initial_residual_returns_the_neighbor_baseline():
    stats = torch.tensor([[100., 250., 50.], [500., 800., 50.]])
    norm = neighbor_normalization(stats)
    assert norm["log_scale"][-1] == 1
    model = ResidualCountModel(0, 64, 0.1, norm).eval()
    torch.testing.assert_close(model.predict_count(stats).float(), stats[:, 0])


def test_fractional_mape_weights_equal_percentage_errors_equally():
    counts = torch.tensor([25., 1000.])
    predictions = torch.tensor([50., 0.], requires_grad=True)
    loss = positive_target_mape(predictions, counts)
    torch.testing.assert_close(loss, torch.tensor(1.))
    loss.backward()
    torch.testing.assert_close(predictions.grad, torch.tensor([1 / 50, -1 / 2000]))
