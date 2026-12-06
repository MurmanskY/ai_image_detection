import torch

from analysis.discrete_attractor import token_flip_rate


def test_token_flip_rate_is_normalized_hamming_distance():
    original = torch.tensor([[1, 2, 3, 4], [5, 5, 5, 5]])
    reencoded = torch.tensor([[1, 2, 0, 0], [5, 5, 5, 5]])
    assert torch.allclose(token_flip_rate(original, reencoded), torch.tensor([0.5, 0.0]))
