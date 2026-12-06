"""Tokenizer-invariant dynamics features and shared sequence models."""

import copy
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn


def binned_means(values, bins=8):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < bins:
        raise ValueError("expected a sequence with at least bins positions")
    return np.stack([np.stack([part.mean() for part in np.array_split(row, bins)])
                     for row in values])


class DynamicsEncoder(nn.Module):
    def __init__(self, channels=3, bins=8, width=32):
        super().__init__()
        self.input = nn.Linear(channels, width)
        self.position = nn.Parameter(torch.randn(bins, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 64, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2)
        self.output = nn.Linear(width, 1)

    def forward(self, values, mask):
        batch, models, bins, channels = values.shape
        hidden = self.input(values.reshape(batch * models, bins, channels))
        hidden = self.encoder(hidden + self.position[None])
        hidden = hidden.mean(dim=1).reshape(batch, models, -1)
        weights = mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.output(pooled).squeeze(-1)


class StaticDynamics(nn.Module):
    def __init__(self, models=3, bins=8, channels=3):
        super().__init__()
        self.network = nn.Sequential(nn.Flatten(), nn.Linear(models * bins * channels, 64),
                                     nn.ReLU(), nn.Linear(64, 1))

    def forward(self, values, mask):
        return self.network(values * mask[..., None, None]).squeeze(-1)


def reference_dropout(batch, rng, probability=0.5):
    mask = torch.as_tensor(rng.rand(*batch.shape[:2]) >= probability,
                           dtype=torch.bool, device=batch.device)
    empty = ~mask.any(dim=1)
    if empty.any():
        mask[empty, 0] = True
    return mask


def forward_with_mask(model, values, mask):
    return model(*values, mask) if isinstance(values, tuple) else model(values, mask)


def train_model(model, train, validation, seed, device, epochs=30):
    train_x, train_y, train_group = train
    val_x, val_y = validation
    train_x = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in train_x) \
        if isinstance(train_x, tuple) else torch.tensor(train_x, dtype=torch.float32, device=device)
    train_y = torch.tensor(train_y, dtype=torch.float32, device=device)
    train_group = np.asarray(train_group)
    val_x = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in val_x) \
        if isinstance(val_x, tuple) else torch.tensor(val_x, dtype=torch.float32, device=device)
    model = model.to(device)
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.RandomState(seed + 5000)
    group_weights = np.ones(3, dtype=np.float64) / 3
    best_state, best_ap = None, -np.inf
    for _ in range(epochs):
        model.train()
        order = rng.permutation(len(train_y))
        for start in range(0, len(train_y), 64):
            indices = order[start:start + 64]
            batch = tuple(x[indices] for x in train_x) if isinstance(train_x, tuple) else train_x[indices]
            labels = train_y[indices]
            groups = train_group[indices]
            mask = reference_dropout(batch[1] if isinstance(batch, tuple) else batch, rng)
            logits = forward_with_mask(model, batch, mask)
            losses = nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction="none")
            real = losses[groups == 0].mean()
            fake_losses, active = [], []
            for group in (1, 2, 3):
                if np.any(groups == group):
                    fake_losses.append(losses[groups == group].mean())
                    active.append(group - 1)
            if active:
                detached = np.array([float(loss.detach().cpu()) for loss in fake_losses])
                group_weights[active] *= np.exp(0.2 * detached)
                group_weights /= group_weights.sum()
                fake = sum(float(group_weights[group]) * loss
                           for group, loss in zip(active, fake_losses))
                loss = 0.5 * real + 0.5 * fake
            else:
                loss = real
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_mask = torch.ones(len(val_y), val_x[1].shape[1] if isinstance(val_x, tuple) else val_x.shape[1],
                                  dtype=torch.bool, device=device)
            val_scores = forward_with_mask(model, val_x, val_mask)
        ap = average_precision_score(val_y, val_scores.float().cpu().numpy())
        if ap > best_ap:
            best_ap = ap
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, float(best_ap), group_weights.tolist()


@torch.inference_mode()
def predict(model, values, device):
    values = tuple(torch.tensor(x, dtype=torch.float32, device=device) for x in values) \
        if isinstance(values, tuple) else torch.tensor(values, dtype=torch.float32, device=device)
    models = values[1].shape[1] if isinstance(values, tuple) else values.shape[1]
    mask = torch.ones(len(values[0] if isinstance(values, tuple) else values), models,
                      dtype=torch.bool, device=device)
    return forward_with_mask(model, values, mask).float().cpu().numpy()
