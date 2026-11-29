import numpy as np

from analysis import cycle_arf_val_protocol as protocol


def test_direct_condition_bank_and_methods():
    assert "residual_l" in protocol.METHODS and "residual_lq" in protocol.METHODS
    assert "residual_lqc" in protocol.METHODS
    assert all(not model.startswith("llamagen") for model in protocol.UNKNOWN_BANK)


def test_imagenet_validation_labels_are_complete_and_zero_based():
    labels = protocol.val_labels()
    assert len(labels) == 50000
    assert min(labels.values()) == 0 and max(labels.values()) == 999


def test_large_calibration_and_test_are_disjoint():
    for seed in protocol.SEEDS:
        reference, selection, calibration, test = protocol.external_split(seed)
        assert len(reference) == 300 and len(selection) == 200
        assert len(calibration) == 3000 and len(test) == 2500
        assert len(np.unique(np.concatenate([reference, selection, calibration, test]))) == 6000


def test_method_conditions_are_original_not_pseudo():
    assert protocol.METHOD_TO_CONDITION["residual_l"] == "l"
    assert protocol.METHOD_TO_CONDITION["residual_lq"] == "lq"
    assert protocol.METHOD_TO_CONDITION["residual_lqc"] == "lqc"
