import torch

from analysis.sampling_kernel import guided_logits, kernel_features, truncate_logits


def test_guided_logits_matches_cfg_formula():
    cond = torch.tensor([1.0, 2.0])
    uncond = torch.tensor([0.0, 1.0])
    assert torch.allclose(guided_logits(cond, uncond, 0.5, 2.0), torch.tensor([0.75, 1.25]))


def test_truncation_preserves_official_top_k_then_top_p_support():
    logits = torch.tensor([[[3.0, 2.0, 1.0, 0.0]]])
    truncated = truncate_logits(logits, top_k=3, top_p=0.7)
    assert torch.isfinite(truncated[0, 0, :2]).all()
    assert not torch.isfinite(truncated[0, 0, 2:]).all()


def test_kernel_features_marks_zero_support_tokens():
    logits = torch.tensor([[[0.0, 1.0, -torch.inf]]])
    violation, logprob = kernel_features(logits, torch.tensor([[2]]), logprob_floor=-10)
    assert violation.item() and logprob.item() == -10
