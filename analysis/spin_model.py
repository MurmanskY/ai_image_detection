"""SPIN local bidirectional semantic–AR interaction and ablations."""

import torch
from torch import nn


class SemanticOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, semantic, dynamics, mask):
        return self.network(semantic.mean(dim=1)).squeeze(-1)


class AROnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, semantic, dynamics, mask):
        hidden = self.input(dynamics).mean(dim=2)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.output(pooled).squeeze(-1)


class ConcatInteraction(nn.Module):
    def __init__(self):
        super().__init__()
        self.semantic = nn.Linear(32, 64)
        self.dynamics = nn.Linear(3, 64)
        self.output = nn.Linear(128, 1)

    def forward(self, semantic, dynamics, mask):
        semantic = self.semantic(semantic).mean(dim=1)
        dynamics = self.dynamics(dynamics).mean(dim=2)
        weights = mask.unsqueeze(-1).to(dynamics.dtype)
        dynamics = (dynamics * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        return self.output(torch.cat([semantic, dynamics], dim=-1)).squeeze(-1)


class SPIN(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.semantic_input = nn.Linear(32, width)
        self.dynamics_input = nn.Linear(3, width)
        self.ar_to_semantic = nn.Linear(width, width)
        self.semantic_to_ar = nn.Linear(width, width)
        self.gate_ar = nn.Linear(width * 2, width)
        self.gate_semantic = nn.Linear(width * 2, width)
        self.output = nn.Linear(width * 2, 1)
        nn.init.zeros_(self.ar_to_semantic.weight)
        nn.init.zeros_(self.ar_to_semantic.bias)
        nn.init.zeros_(self.semantic_to_ar.weight)
        nn.init.zeros_(self.semantic_to_ar.bias)

    def forward(self, semantic, dynamics, mask):
        semantic = self.semantic_input(semantic)
        dynamics = self.dynamics_input(dynamics)
        batch, models, positions, width = dynamics.shape
        semantic_shared = semantic[:, None].expand(batch, models, positions, width)
        gate_s = torch.sigmoid(self.gate_semantic(torch.cat([semantic_shared, dynamics], dim=-1)))
        gate_a = torch.sigmoid(self.gate_ar(torch.cat([dynamics, semantic_shared], dim=-1)))
        semantic_updated = semantic_shared + gate_s * self.ar_to_semantic(dynamics)
        dynamics_updated = dynamics + gate_a * self.semantic_to_ar(semantic_shared)
        weights = mask[:, :, None, None].to(dynamics_updated.dtype)
        dynamics_updated = (dynamics_updated * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        semantic_updated = (semantic_updated * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)
        pooled = torch.cat([semantic_updated.mean(dim=1), dynamics_updated.mean(dim=1)], dim=-1)
        return self.output(pooled).squeeze(-1)
