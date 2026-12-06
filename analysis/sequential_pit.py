"""Sequential probability-integral-transform features for AR image detectors."""

import torch


@torch.inference_mode()
def randomized_pit(logits, gt_idx, uniforms):
    """Transform categorical tokens by F(z-) + V p(z), with V in [0, 1)."""
    if logits.shape[:2] != gt_idx.shape or uniforms.shape != gt_idx.shape:
        raise ValueError("logits, token indices and uniforms have incompatible shapes")
    probabilities = torch.softmax(logits.float(), dim=-1)
    indices = gt_idx.long().unsqueeze(-1)
    probability = probabilities.gather(-1, indices).squeeze(-1)
    cumulative = probabilities.cumsum(dim=-1).gather(-1, indices).squeeze(-1)
    return (cumulative - probability + uniforms.to(probability.device) * probability).clamp(0, 1)


def ks_uniformity(pit):
    """Return sqrt(L) times the two-sided KS distance from Uniform(0,1)."""
    if pit.ndim != 2 or pit.shape[1] < 1:
        raise ValueError("expected a batch of non-empty PIT sequences")
    ordered = torch.sort(pit.float(), dim=1).values
    length = pit.shape[1]
    device = pit.device
    upper = torch.arange(1, length + 1, device=device).float() / length
    lower = torch.arange(0, length, device=device).float() / length
    distance = torch.maximum(upper - ordered, ordered - lower).amax(dim=1)
    return distance * length**0.5
