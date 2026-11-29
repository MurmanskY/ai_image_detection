"""独立复算外部伪条件 P0 的全部指标、划分和 Raw/Q 复制误差。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_external_conditions as conditions  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(conditions.OUT, "external_conditions.json")) as f:
        results = json.load(f)
    labels = np.load(conditions.label_path())
    assert {name: len(labels[name]) for name in conditions.DATASETS} == conditions.COUNTS
    for name in conditions.DATASETS:
        assert np.all((labels[name] >= 0) & (labels[name] < 1000))
    counts = {"scores": 0, "calibration_test_pairs": 0, "family_exclusions": 0}
    max_error = 0.0
    for seed in conditions.SEEDS:
        for bank_mode in ("bank_excluded", "full_reference_bank"):
            for target in conditions.base.TARGETS:
                for method in conditions.METHODS:
                    saved = np.load(conditions.score_path(bank_mode, target, method, seed))
                    archived = results["seeds"][str(seed)][bank_mode][target][method]
                    assert len(saved["cal"]) == 500 and len(saved["test"]) == 800
                    assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                    expected_bank = (conditions.base.BANKS[target] if bank_mode == "bank_excluded"
                                     else tuple(conditions.c2i.MODELS))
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
                    counts["calibration_test_pairs"] += 1
    recomputed = conditions.summarize(results)
    for bank_mode in recomputed:
        for method in conditions.METHODS:
            assert np.allclose(recomputed[bank_mode][method]["macro_AUROC_per_seed"],
                               results["summary"][bank_mode][method]["macro_AUROC_per_seed"])
            assert np.isclose(recomputed[bank_mode][method]["mean"],
                              results["summary"][bank_mode][method]["mean"])
    replication_error = results["replication_max_score_error_raw_q"]
    assert replication_error < 1e-6
    report = {"counts": counts, "max_AUROC_error": max_error,
              "replication_max_score_error_raw_q": replication_error,
              "pseudo_conditions_checked": True, "summary_recomputed": True,
              "direct_oracle_LQ_status": results["config"]["direct_oracle_LQ_status"],
              "passed": True}
    with open(os.path.join(conditions.OUT, "external_conditions_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
