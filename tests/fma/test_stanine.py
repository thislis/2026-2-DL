import numpy as np
import pytest
import torch
from scipy.special import ndtr

from music_popularity.fma.stanine import (Z_CUTOFFS, StanineModel, decode_logits, fit_label_spec,
                                         label_grades, ordinal_loss)


def test_integer_label_mapping_matches_midrank_including_ties_and_unseen_counts():
    counts = np.repeat(np.arange(50, 250, 2), 3)
    spec = fit_label_spec(counts, np.arange(len(counts)), "dataset")
    held_out = np.arange(301)
    rank = (counts.searchsorted(held_out, "left") + counts.searchsorted(held_out, "right")) / (2 * len(counts))
    percentiles = np.clip(rank, .5 / len(counts), 1 - .5 / len(counts))
    expected = 1 + np.searchsorted(ndtr(Z_CUTOFFS), percentiles, "right")
    np.testing.assert_array_equal(label_grades(held_out, spec["cutoffs"]), expected)
    assert label_grades(spec["cutoffs"], spec["cutoffs"]).tolist() == list(range(2, 10))


def test_ordinal_loss_reaches_both_encoders_and_probabilities_sum_to_one():
    torch.manual_seed(17)
    model = StanineModel(4, "neighbors", channels=(4, 4, 4, 4), d_token=8, n_heads=2, n_blocks=1, dropout=0.)
    inputs = (torch.randn(2, 1, 32, 32), torch.randn(2, 148), torch.tensor([1, 2]),
              torch.ones(2, 32, dtype=torch.bool), torch.tensor([[100., 200., 50.], [50., 80., 10.]]))
    logits = model(*inputs)
    grade, probabilities = decode_logits(logits)
    assert logits.shape == (2, 8) and (logits[:, :-1] > logits[:, 1:]).all()
    assert (probabilities >= 0).all() and grade.tolist() == (1 + (logits >= 0).sum(1)).tolist()
    torch.testing.assert_close(probabilities.sum(1), torch.ones(2))
    torch.testing.assert_close(model.expected_grade(*inputs), probabilities @ torch.arange(1., 10.))
    ordinal_loss(logits, torch.tensor([2, 8])).backward()
    assert model.audio_encoder.blocks[0][0].weight.grad.abs().sum() > 0
    assert model.tabular_encoder.numeric_weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="neighbor"):
        model(*inputs[:4])
