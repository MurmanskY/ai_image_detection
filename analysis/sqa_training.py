"""Risk-aligned Brier training for the QS adapter."""

import numpy as np
import torch

from analysis import coverage_dropout_semantic_provenance as acdd


def train_adapter_brier(semantic_head, semantic_train, provenance_train, labels,
                        semantic_val, provenance_val, val_labels, seed, coverage_dropout,
                        provenance_dim=acdd.PROVENANCE_DIM, risk_constrained=False, attention=False):
    if attention:
        raise ValueError("Brier-aligned P1 uses the standard aggregate adapter")
    torch.manual_seed(seed)
    adapter = torch.nn.Sequential(
        torch.nn.Linear(provenance_dim * 2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
    torch.nn.init.zeros_(adapter[-1].weight)
    torch.nn.init.zeros_(adapter[-1].bias)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=0.01)
    rng = np.random.RandomState(seed + 3000)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    val_labels = np.asarray(val_labels)
    initial = acdd.validation_logit(semantic_head, adapter, semantic_val, provenance_val).sigmoid().numpy()
    best_brier = float(np.mean((initial - val_labels) ** 2))
    best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
    for _ in range(20):
        order = rng.permutation(len(labels))
        dropout_probability = 0.5 if coverage_dropout is True else float(coverage_dropout)
        for start in range(0, len(order), 64):
            indices = torch.tensor(order[start:start + 64], dtype=torch.long)
            batch_prov = provenance_train[indices]
            if dropout_probability > 0:
                mask = torch.tensor(rng.rand(*batch_prov.shape[:2]) < dropout_probability, dtype=torch.bool)
                empty = ~mask.any(dim=1)
                if empty.any():
                    mask[empty, 0] = True
            else:
                mask = None
            optimizer.zero_grad()
            with torch.inference_mode():
                anchor = semantic_head(semantic_train[indices]).squeeze(-1)
            correction = adapter(acdd.aggregate(batch_prov, mask)).squeeze(-1)
            probability = (anchor + correction).sigmoid()
            loss = ((probability - labels[indices]) ** 2).mean()
            loss.backward()
            optimizer.step()
        scores = acdd.validation_logit(semantic_head, adapter, semantic_val, provenance_val).sigmoid().numpy()
        brier = float(np.mean((scores - val_labels) ** 2))
        if brier < best_brier:
            best_brier = brier
            best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    return adapter.eval(), {"initial_val_Brier": float(np.mean((initial - val_labels) ** 2)),
                            "best_val_Brier": best_brier, "risk_aligned": True}
