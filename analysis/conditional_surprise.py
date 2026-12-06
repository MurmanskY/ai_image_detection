"""Conditional standardized log-probability surprises."""

import torch


def conditional_surprise(logits, gt_idx, epsilon=1e-8):
    probabilities = logits.float().softmax(dim=-1)
    logprobabilities = logits.float().log_softmax(dim=-1)
    mean = (probabilities * logprobabilities).sum(dim=-1)
    second_moment = (probabilities * logprobabilities.square()).sum(dim=-1)
    variance = (second_moment - mean.square()).clamp(min=0)
    observed = logprobabilities.gather(-1, gt_idx.long().unsqueeze(-1)).squeeze(-1)
    return (observed - mean) / torch.sqrt(variance + epsilon), mean, variance
