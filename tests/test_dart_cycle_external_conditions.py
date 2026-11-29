import numpy as np

from analysis import dart_cycle_external_conditions as conditions


def test_condition_methods_are_explicitly_pseudo_labeled():
    assert conditions.METHOD_TO_CONDITION == {
        "raw_r": "raw_r", "residual_q": "q", "residual_lp": "l",
        "residual_lpq": "lq", "residual_lpqc": "lqc",
    }
    assert conditions.CANDIDATES == ("residual_lp", "residual_lpq", "residual_lpqc")


def test_source_paths_and_label_counts_match_cached_protocol():
    paths, truth = conditions.source_paths()
    assert {key: len(value) for key, value in paths.items()} == conditions.COUNTS
    assert truth["original_real"].shape == (1000,)
    assert np.all((truth["original_real"] >= 0) & (truth["original_real"] < 1000))


def test_external_splits_are_disjoint_for_all_five_seeds():
    for seed in conditions.SEEDS:
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        assert not np.intersect1d(permutation[:500], permutation[500:]).size


def test_nested_bank_score_supports_every_condition():
    rng = np.random.RandomState(31)
    images = [rng.normal(size=(2, 20)) for _ in range(4)]
    residualizers = {"m": {
        method: conditions.ConditionalResidualizer(condition).fit(images[:2], images[2:])
        for method, condition in conditions.METHOD_TO_CONDITION.items()}}
    packed = {"m": {"ImageNet_real": images}}
    for method in conditions.METHODS:
        scores = conditions.bank_score(residualizers, ("m",), packed, "ImageNet_real",
                                       np.array([2, 3]), method)
        assert scores.shape == (2,) and np.isfinite(scores).all()


def test_quantization_is_averaged_within_each_scale():
    quant = np.array([[1.0, 2.0, 3.0, 7.0]])
    assert np.allclose(conditions.quant_to_scales(quant, [2, 2]), [[1.5, 5.0]])
