import numpy as np

from analysis import d3qe_unknown_families as d3qe


def entry(auroc):
    return {"AUROC": auroc, "FPR": 0.0, "FPR_one_sided_95_upper": 0.01,
            "TPR@0.1%FPR": 0.1, "TPR@1%FPR": 0.2, "TPR@5%FPR": 0.3}


def test_d3qe_summary_uses_completed_seeds_and_targets():
    results = {"seeds": {
        "0": {"RAR_fake": entry(0.6)},
        "2": {"RAR_fake": entry(0.8)},
    }}
    summary = d3qe.summarize(results)
    assert summary["macro_AUROC_per_seed"] == [0.6, 0.8]
    assert np.isclose(summary["mean"], 0.7)
    assert summary["per_target_mean_AUROC"] == {"RAR_fake": 0.7}


def test_d3qe_summary_single_seed_has_zero_std():
    summary = d3qe.summarize({"seeds": {"4": {"VAR_fake": entry(0.75)}}})
    assert summary["std"] == 0.0
