"""Exact CFG and truncated-categorical sampling-kernel features."""

import torch


def guided_logits(cond_logits, uncond_logits, guidance_delta, temperature=1.0):
    if cond_logits.shape != uncond_logits.shape:
        raise ValueError("conditional and unconditional logits must have equal shapes")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    return ((1 + guidance_delta) * cond_logits - guidance_delta * uncond_logits) / temperature


def truncate_logits(logits, top_k=0, top_p=0.0):
    """Match VAR's official top-k-then-top-p masking order without mutating input."""
    output = logits.float().clone()
    if top_k > 0:
        threshold = output.topk(top_k, largest=True, sorted=False, dim=-1).values.amin(dim=-1, keepdim=True)
        output.masked_fill_(output < threshold, -torch.inf)
    if top_p > 0:
        sorted_logits, sorted_indices = output.sort(dim=-1, descending=False)
        remove = sorted_logits.softmax(dim=-1).cumsum(dim=-1) <= (1 - top_p)
        remove[..., -1:] = False
        output.masked_fill_(remove.scatter(-1, sorted_indices, remove), -torch.inf)
    return output


def kernel_features(logits, gt_idx, logprob_floor=-50.0):
    """Return per-token support violations and normalized log probabilities."""
    indices = gt_idx.long().unsqueeze(-1)
    logprob = logits.log_softmax(dim=-1).gather(-1, indices).squeeze(-1)
    violation = ~torch.isfinite(logprob)
    return violation, logprob.clamp(min=logprob_floor)
