import torch

from analysis.spin_model import AROnly, ConcatInteraction, SPIN, SemanticOnly


def test_spin_and_ablation_shapes():
    semantic = torch.randn(2, 256, 32)
    dynamics = torch.randn(2, 3, 256, 3)
    mask = torch.ones(2, 3, dtype=torch.bool)
    for model in (SPIN(), SemanticOnly(), AROnly(), ConcatInteraction()):
        assert model(semantic, dynamics, mask).shape == (2,)


def test_spin_respects_reference_mask():
    model = SPIN()
    semantic = torch.randn(2, 256, 32)
    dynamics = torch.randn(2, 3, 256, 3)
    mask = torch.tensor([[True, False, False], [True, False, False]])
    changed = dynamics.clone()
    changed[:, 1:] = 1000
    assert torch.allclose(model(semantic, dynamics, mask), model(semantic, changed, mask), atol=1e-6)
