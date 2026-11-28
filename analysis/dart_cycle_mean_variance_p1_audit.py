"""独立复算 P1 均值—方差实验的指标、汇总与 P0 一致性。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_mean_variance_p1 as p1  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric  # noqa: E402


def main():
    with open(os.path.join(p1.OUT, "dart_cycle_mean_variance_p1.json")) as f:
        results = json.load(f)
    counts = {"fold_seeds": 0, "scores": 0, "thresholds": 0, "TPR_points": 0}
    max_error = 0.0
    for target in p1.external.TARGETS:
        for seed in p1.SEEDS:
            entry = results["folds"][target]["seeds"][str(seed)]["metrics"]
            for method in p1.METHODS:
                saved = np.load(p1.score_path(target, seed, method))
                assert np.isfinite(saved["test"]).all() and np.isfinite(saved["cal"]).all()
                assert saved["test"].shape == (p1.external.N_TEST_REAL + p1.external.N_TEST_FAKE,)
                assert saved["cal"].shape == (200,)
                tau = conformal_tau(saved["cal"])
                assert np.isclose(tau, saved["threshold"])
                recomputed = metric(saved["y"], saved["test"], p1.external.N_TEST_REAL, tau)
                archived = entry[method]
                for key in ("AUROC", "AP", "FPR", "TPR@0.1%FPR", "TPR@1%FPR",
                            "TPR@5%FPR", "TPR@10%FPR"):
                    assert np.isclose(recomputed[key], archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                counts["scores"] += 1
                counts["thresholds"] += 1
                counts["TPR_points"] += 4
            counts["fold_seeds"] += 1
    recomputed = p1.summarize(results)
    for method in p1.METHODS:
        assert np.allclose(recomputed[method]["macro_AUROC_per_seed"],
                           results["summary"][method]["macro_AUROC_per_seed"])
        assert np.isclose(recomputed[method]["mean"], results["summary"][method]["mean"])
    replication_error = results["replication_max_score_error_M1_vs_P0"]
    assert replication_error < 1e-6
    report = {"counts": counts, "max_AUROC_error": max_error,
              "replication_max_score_error_M1_vs_P0": replication_error,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(p1.OUT, "cycle_mean_variance_p1_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
