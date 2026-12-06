import torch

from analysis.conditional_surprise import conditional_surprise


def test_conditional_surprise_matches_manual_moments():
    probabilities = torch.tensor([0.2, 0.5, 0.3])
    logits = probabilities.log().view(1, 1, 3)
    surprise, mean, variance = conditional_surprise(logits, torch.tensor([[1]]))
    expected_mean = (probabilities * probabilities.log()).sum()
    expected_variance = (probabilities * probabilities.log().square()).sum() - expected_mean.square()
    expected = (probabilities.log()[1] - expected_mean) / (expected_variance + 1e-8).sqrt()
    assert torch.allclose(surprise[0, 0], expected)
    assert torch.allclose(mean[0, 0], expected_mean)
    assert torch.allclose(variance[0, 0], expected_variance)


def test_conditional_surprise_is_invariant_to_logit_shift():
    probabilities = torch.tensor([0.2, 0.5, 0.3])
    tokens = torch.tensor([[1]])
    first, _, _ = conditional_surprise(probabilities.log().view(1, 1, 3), tokens)
    shifted, _, _ = conditional_surprise((probabilities.log() + 4).view(1, 1, 3), tokens)
    assert torch.allclose(first, shifted)
