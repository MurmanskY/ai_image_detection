import numpy as np
import torch

from analysis import coverage_dropout_semantic_provenance as acdd


def test_aggregate_mean_max_and_numpy_input():
    provenance = np.array([[[1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [4.0, 5.0, 6.0, 7.0]]])
    mask = np.array([[True, False, True]])
    aggregated = acdd.aggregate(provenance, mask).numpy()
    assert np.allclose(aggregated[0, :4], [2.5, 3.5, 4.5, 5.5])
    assert np.allclose(aggregated[0, 4:], [4.0, 5.0, 6.0, 7.0])


def test_zero_initialized_adapter_exactly_matches_semantic_anchor():
    semantic = torch.tensor([[0.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    head = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 1.0]]))
    labels = torch.tensor([0.0, 1.0])
    provenance = torch.tensor([[[1.0, 2.0, 3.0, 4.0]] * 3] * 2)
    baseline = acdd.validation_logit(head, None, semantic, provenance)
    adapter, info = acdd.train_adapter(
        head, semantic, provenance, labels, semantic, provenance, labels.numpy(), 0, True)
    adapted = acdd.validation_logit(head, adapter, semantic, provenance)
    assert info["initial_val_AP"] == 1.0
    assert info["best_val_AP"] == 1.0
    assert np.allclose(adapted.numpy(), baseline.numpy())


def test_calibration_gate_uses_only_real_score_drift():
    semantic = torch.tensor([[0.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    head = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 1.0]]))
    provenance = torch.zeros((2, 3, 4), dtype=torch.float32)
    adapter = torch.nn.Linear(8, 1)
    with torch.no_grad():
        adapter.weight.zero_()
        adapter.bias.fill_(0.6)
    enabled, ratio = acdd.calibration_gate(head, adapter, semantic, provenance)
    assert enabled and np.isclose(ratio, 0.6 / np.std([-1.0, 2.0], ddof=1))
    with torch.no_grad():
        adapter.bias.fill_(2.0)
    enabled, _ = acdd.calibration_gate(head, adapter, semantic, provenance)
    assert not enabled


def test_quantile_gate_has_distribution_free_finite_sample_bound():
    semantic = torch.tensor([[0.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    head = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 1.0]]))
    provenance = torch.zeros((2, 3, 4), dtype=torch.float32)
    adapter = torch.nn.Linear(8, 1)
    with torch.no_grad():
        adapter.weight.zero_()
        adapter.bias.zero_()
    enabled, ratio, bound = acdd.quantile_calibration_gate(
        head, adapter, semantic, provenance, alpha=0.05, beta=0.05)
    assert enabled and ratio == 0.0
    assert np.isclose(bound, 0.05 + np.sqrt(np.log(40) / (2 * len(semantic))))


def test_quantile_shrinkage_preserves_direction_and_bound():
    semantic = torch.tensor([[0.0, -1.0], [1.0, 1.0]], dtype=torch.float32)
    head = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.tensor([[1.0, 1.0]]))
    provenance = torch.zeros((2, 3, 4), dtype=torch.float32)
    adapter = torch.nn.Linear(8, 1)
    with torch.no_grad():
        adapter.weight.zero_()
        adapter.bias.fill_(2.0)
    scale, ratio, bound = acdd.quantile_calibration_scale(
        head, adapter, semantic, provenance, alpha=0.05, beta=0.05)
    anchor_std = np.std([-1.0, 2.0], ddof=1)
    assert np.isclose(scale, 0.5 * anchor_std / 2.0)
    assert np.isclose(ratio, 2.0 / anchor_std)
    adapted = acdd.validation_logit_scaled(head, adapter, semantic, provenance, scale)
    anchor = acdd.validation_logit(head, None, semantic, provenance)
    correction = adapted - anchor
    assert np.allclose(correction.numpy(), scale * 2.0)
    assert np.isclose(bound, 0.05 + np.sqrt(np.log(40) / (2 * len(semantic))))


def test_attention_adapter_zero_initialization_and_mask():
    adapter = acdd.AttentionAdapter(4)
    provenance = torch.randn(3, 2, 4)
    mask = torch.tensor([[True, False], [False, True], [True, True]])
    output = adapter(provenance, mask)
    assert output.shape == (3, 1)
    assert torch.allclose(output, torch.zeros_like(output))



def test_fit_residualizers_supports_explicit_bank_subset(monkeypatch):
    class DummyResidualizer:
        def __init__(self, condition):
            self.condition = condition

        def fit(self, reference, selection):
            return self

    monkeypatch.setattr(acdd, "ConditionalResidualizer", DummyResidualizer)
    real_packed = {"a": [np.zeros(19)], "b": [np.ones(19)]}
    output = acdd.fit_residualizers(real_packed, [0], [0], bank=("a",))
    assert set(output) == {"a"}
    assert set(output["a"]) == {"q", "lq"}
