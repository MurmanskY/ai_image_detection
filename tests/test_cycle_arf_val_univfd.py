import numpy as np
import torch

from analysis import cycle_arf_val_univfd as univfd


def test_linear_univfd_head_trains_with_grad_enabled():
    rng = np.random.RandomState(0)
    real = rng.normal(loc=-1.0, size=(20, 4))
    fake = rng.normal(loc=1.0, size=(20, 4))
    features = np.concatenate([real, fake]).astype(np.float32)
    labels = np.array([0] * 20 + [1] * 20)
    head, best_ap = univfd.train_linear(features, labels, (features, labels), seed=0)
    assert 0.0 <= best_ap <= 1.0
    with torch.inference_mode():
        scores = head(torch.tensor(features)).detach().numpy()
    assert np.isfinite(scores).all()
