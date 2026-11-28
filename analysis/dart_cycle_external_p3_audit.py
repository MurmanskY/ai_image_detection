"""独立复算 P3 外部 real/fake、家族留出和 FPR/FN 指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_external_p3 as p3  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(p3.OUT, "dart_cycle_external_p3.json")) as f:
        results = json.load(f)
    with open(os.path.join(p3.OUT, "manifest.json")) as f:
        manifest = json.load(f)
    assert {key: len(value) for key, value in manifest.items()} == p3.COUNTS
    counts = {"scores": 0, "external_calibration_test_pairs": 0, "family_exclusions": 0}
    max_error = 0.0
    for seed in p3.SEEDS:
        for bank_mode in ("bank_excluded", "full_reference_bank"):
            for target in p3.TARGETS:
                for method in p3.METHODS:
                    path = os.path.join(p3.OUT, f"scores_{bank_mode}_{target}_{method}_seed{seed}.npz")
                    saved = np.load(path)
                    archived = results["seeds"][str(seed)][bank_mode][target][method]
                    assert len(saved["cal"]) == 500 and len(saved["test"]) == 800
                    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                    expected_bank = p3.BANKS[target] if bank_mode == "bank_excluded" else tuple(p3.c2i.MODELS)
                    assert tuple(saved["models"]) == expected_bank
                    if bank_mode == "bank_excluded":
                        counts["family_exclusions"] += 1
                    tau = conformal_tau(saved["cal"])
                    assert np.isclose(tau, saved["threshold"])
                    recomputed = metric(saved["y"], saved["test"], 500, tau)
                    real, fake = saved["test"][:500], saved["test"][500:]
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    recomputed.update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, 500, z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 300,
                    })
                    for key, value in recomputed.items():
                        assert np.allclose(value, archived[key])
                    max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                    counts["scores"] += 1
                    counts["external_calibration_test_pairs"] += 1
    recomputed = p3.summarize(results)
    for bank_mode in recomputed:
        for method in p3.METHODS:
            assert np.allclose(recomputed[bank_mode][method]["macro_AUROC_per_seed"],
                               results["summary"][bank_mode][method]["macro_AUROC_per_seed"])
            assert np.isclose(recomputed[bank_mode][method]["mean"],
                              results["summary"][bank_mode][method]["mean"])
    report = {"counts": counts, "max_AUROC_error": max_error,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(p3.OUT, "cycle_external_p3_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
