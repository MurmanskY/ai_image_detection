import numpy as np
import torch

from analysis.tide_dynamics import DynamicsEncoder, binned_means, reference_dropout


def test_binned_means_aligns_arbitrary_lengths():
    values = np.arange(16).reshape(1, 16)
    assert binned_means(values, bins=8).shape == (1, 8)
    assert np.allclose(binned_means(values)[0], [0.5, 2.5, 4.5, 6.5, 8.5, 10.5, 12.5, 14.5])


def test_dynamics_encoder_shares_sequence_model_across_references():
    model = DynamicsEncoder()
    values = torch.randn(2, 3, 8, 3)
    mask = torch.ones(2, 3, dtype=torch.bool)
    assert model(values, mask).shape == (2,)


def test_reference_dropout_never_removes_all_references():
    values = torch.zeros(16, 3, 8, 3)
    mask = reference_dropout(values, np.random.RandomState(0), probability=1.0)
    assert mask.any(dim=1).all()
