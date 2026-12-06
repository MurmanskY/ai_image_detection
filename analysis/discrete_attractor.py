"""Discrete attractor certificates for VQ-tokenized images."""

import torch


def token_flip_rate(original_tokens, reencoded_tokens):
    if original_tokens.shape != reencoded_tokens.shape or original_tokens.ndim != 2:
        raise ValueError("expected equally shaped token matrices")
    return (original_tokens != reencoded_tokens).float().mean(dim=1)
