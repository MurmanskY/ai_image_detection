"""独立复算参考 bank 消融的指标、成本与配对差值。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_bank_ablation as bank  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def check(path, archived, models=None):
    saved = np.load(path)
    assert len(saved["cal"]) == 3000 and len(saved["test"]) == 3500
    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
    if models is not None:
        assert tuple(saved["models"]) == models
    threshold = conformal_tau(saved["cal"])
    assert np.isclose(threshold, saved["threshold"])
    recomputed = metric(saved["y"], saved["test"], 2500, threshold)
    real, fake = saved["test"][:2500], saved["test"][2500:]
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    recomputed.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, 2500, z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 1000,
    })
    for key, value in recomputed.items():
        assert np.allclose(value, archived[key])
    return abs(recomputed["AUROC"] - archived["AUROC"])


def main():
    results = json.load(open(os.path.join(bank.OUT, "qs_bank_ablation.json")))
    count, max_error = 0, 0.0
    costs = bank.extraction_costs()
    for seed in protocol.SEEDS:
        archived = results["seeds"][str(seed)]
        max_error = max(max_error, check(bank.semantic_path(seed), archived["semantic"]))
        count += 1
        for subset in bank.SUBSETS:
            name = bank.subset_name(subset)
            max_error = max(max_error, check(bank.score_path(subset, seed), archived[name], subset))
            count += 1
            diagnostics = archived[name]["diagnostics"]
            assert diagnostics["real_test_correction_tail"] <= diagnostics["disagreement_bound"] + 1e-12
            candidate, baseline = np.load(bank.score_path(subset, seed)), np.load(bank.semantic_path(seed))
            delta, interval = bank.paired_boot_macro_fast(
                {"main": (candidate["y"], candidate["test"], baseline["test"])},
                n_boot=2000, seed=141000 + seed)
            paired = results["paired"][name][str(seed)]
            assert np.isclose(paired["candidate_minus_semantic_bootstrap"], delta)
            assert np.allclose(paired["CI95"], interval)
            assert np.isclose(results["summary"][name]["estimated_AR_seconds_per_image"],
                              sum(costs[model] for model in subset))
    recomputed = bank.summarize(results)
    for name, summary in recomputed.items():
        for key, value in summary.items():
            if key == "models":
                assert tuple(value) == tuple(results["summary"][name][key])
            else:
                assert np.allclose(value, results["summary"][name][key])
    report = {"scores": count, "max_AUROC_error": max_error,
              "tail_bounds_checked": True, "costs_recomputed": True,
              "paired_deltas_checked": True, "summary_recomputed": True, "passed": True}
    with open(os.path.join(bank.OUT, "qs_bank_ablation_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
