"""独立复算 P0 条件消融的全部逐图指标和汇总。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_condition_p0 as p0  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric  # noqa: E402


def main():
    with open(os.path.join(p0.OUT, "dart_cycle_condition_p0.json")) as f:
        results = json.load(f)
    counts = {"fold_seeds": 0, "scores": 0, "thresholds": 0, "TPR_points": 0}
    max_error = {"AUROC": 0.0, "TPR": 0.0, "FPR": 0.0}
    for target in p0.external.TARGETS:
        for seed in p0.SEEDS:
            entry = results["folds"][target]["seeds"][str(seed)]
            for condition in p0.CONDITIONS:
                for component in p0.COMPONENTS:
                    saved = np.load(p0.score_path(target, seed, condition, component))
                    assert saved["test"].shape == (p0.external.N_TEST_REAL + p0.external.N_TEST_FAKE,)
                    assert saved["cal"].shape == (200,)
                    assert np.isfinite(saved["test"]).all() and np.isfinite(saved["cal"]).all()
                    assert np.array_equal(saved["y"], np.array(
                        [0] * p0.external.N_TEST_REAL + [1] * p0.external.N_TEST_FAKE))
                    tau = conformal_tau(saved["cal"])
                    assert np.isclose(tau, saved["threshold"])
                    recomputed = metric(saved["y"], saved["test"], p0.external.N_TEST_REAL, tau)
                    archived = entry[condition][component]
                    max_error["AUROC"] = max(max_error["AUROC"],
                                             abs(recomputed["AUROC"] - archived["AUROC"]))
                    max_error["FPR"] = max(max_error["FPR"], abs(recomputed["FPR"] - archived["FPR"]))
                    for level in ("0.1", "1", "5", "10"):
                        key = f"TPR@{level}%FPR"
                        max_error["TPR"] = max(max_error["TPR"], abs(recomputed[key] - archived[key]))
                        counts["TPR_points"] += 1
                    counts["scores"] += 1
                    counts["thresholds"] += 1
            counts["fold_seeds"] += 1
    recomputed_summary = p0.summarize(results)
    for condition in p0.CONDITIONS:
        for seed_index, seed in enumerate(p0.SEEDS):
            assert np.isclose(recomputed_summary[condition]["macro_AUROC_per_seed"][seed_index],
                              results["summary"][condition]["macro_AUROC_per_seed"][seed_index])
        assert np.isclose(recomputed_summary[condition]["mean"], results["summary"][condition]["mean"])
    assert max(value for value in max_error.values()) < 1e-12
    replication_error = results["replication_max_score_error_vs_cycle_validation"]
    assert replication_error is not None and replication_error < 1e-6
    report = {"counts": counts, "max_metric_error": max_error,
              "replication_max_score_error_vs_cycle_validation": replication_error,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(p0.OUT, "cycle_condition_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
