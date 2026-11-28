import numpy as np
import torch

from analysis import dart_cycle_external_p3 as p3


def test_external_banks_strictly_exclude_target_family():
    assert all(not model.startswith("llamagen") for model in p3.BANKS["LlamaGen_fake"])
    assert all(not model.startswith("rar") for model in p3.BANKS["RAR_fake"])
    assert all(not model.startswith("var") for model in p3.BANKS["VAR_fake"])


def test_external_pack_requires_only_quantization_and_reconstruction(tmp_path, monkeypatch):
    monkeypatch.setattr(p3, "FEATURE_DIR", str(tmp_path))
    features = {
        "quant_err": torch.tensor([[1.0, 2.0, 3.0, 4.0]]),
        "rec_err": torch.tensor([0.25]),
        "scale_lengths": [2, 2],
    }
    torch.save(features, p3.feature_path("ImageNet_real", "var_d20"))
    packed = p3.pack("ImageNet_real", "var_d20")
    assert len(packed) == 1 and packed[0].shape == (2, 20)
    assert np.array_equal(packed[0][:, :16], np.zeros((2, 16)))
    assert np.allclose(packed[0][:, 18], [1.5, 3.5])
    assert np.allclose(packed[0][:, 19], 0.25)


def test_external_protocol_uses_disjoint_large_calibration_and_test():
    for seed in p3.SEEDS:
        permutation = np.random.RandomState(7000 + seed).permutation(p3.COUNTS["ImageNet_real"])
        calibration, test = permutation[:500], permutation[500:]
        assert len(calibration) == len(test) == 500
        assert not np.intersect1d(calibration, test).size


def test_bank_score_indexes_nested_model_and_dataset_cache():
    rng = np.random.RandomState(22)
    images = [rng.normal(size=(2, 20)) for _ in range(4)]
    residualizers = {"m": {
        method: p3.ConditionalResidualizer({"raw_r": "raw_r", "residual_q": "q"}[method]).fit(
            images[:2], images[2:]) for method in p3.METHODS}}
    packed = {"m": {"ImageNet_real": images}}
    for method in p3.METHODS:
        scores = p3.bank_score(residualizers, ("m",), packed, "ImageNet_real",
                               np.array([2, 3]), method)
        assert scores.shape == (2,) and np.isfinite(scores).all()
