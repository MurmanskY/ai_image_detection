import numpy as np
import torch

from analysis.sequential_pit import ks_uniformity, randomized_pit


def test_randomized_pit_matches_manual_categorical_calculation():
    logits = torch.log(torch.tensor([[[0.2, 0.5, 0.3]]]))
    pit = randomized_pit(logits, torch.tensor([[1]]), torch.tensor([[0.25]]))
    assert torch.allclose(pit, torch.tensor([[0.325]]), atol=1e-6)


def test_matched_categorical_sequence_has_small_ks_distance():
    rng = np.random.default_rng(7)
    probabilities = np.array([0.2, 0.5, 0.3])
    tokens = torch.from_numpy(rng.choice(3, size=(1, 20000), p=probabilities))
    logits = torch.log(torch.from_numpy(probabilities)).float().view(1, 1, 3).expand(1, 20000, 3)
    uniforms = torch.from_numpy(rng.random((1, 20000)).astype(np.float32))
    pit = randomized_pit(logits, tokens, uniforms)
    assert 0 <= float(ks_uniformity(pit)[0]) < 2.0


def test_ks_uniformity_uses_standard_two_sided_definition():
    pit = torch.tensor([[0.1, 0.2, 0.7]])
    expected = np.sqrt(3) * max(1 / 3 - 0.1, 2 / 3 - 0.2, 0.7 - 2 / 3)
    assert np.isclose(float(ks_uniformity(pit)[0]), expected)


def test_conditional_pit_removes_serial_dependence():
    rng = np.random.default_rng(19)
    n = 10000
    z0 = rng.choice(2, size=n, p=[0.4, 0.6])
    conditional = np.where(z0[:, None] == 0,
                           np.array([0.7, 0.3]), np.array([0.1, 0.9]))
    z1 = np.array([rng.choice(2, p=row) for row in conditional])
    logits0 = torch.log(torch.tensor([0.4, 0.6])).view(1, 1, 2).expand(1, n, 2)
    logits1 = torch.log(torch.from_numpy(conditional)).float().unsqueeze(0)
    uniforms = torch.from_numpy(rng.random((2, n)).astype(np.float32))
    pit0 = randomized_pit(logits0, torch.from_numpy(z0).view(1, n), uniforms[:1])
    pit1 = randomized_pit(logits1, torch.from_numpy(z1).view(1, n), uniforms[1:])
    assert abs(float(np.corrcoef(z0, z1)[0, 1])) > 0.1
    assert abs(float(np.corrcoef(pit0.numpy()[0], pit1.numpy()[0])[0, 1])) < 0.04
    assert float(ks_uniformity(pit0)[0]) < 2.0
    assert float(ks_uniformity(pit1)[0]) < 2.0
