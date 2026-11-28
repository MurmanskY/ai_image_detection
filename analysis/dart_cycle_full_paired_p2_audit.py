"""独立复算 P2 Full/Raw 严格配对及 false-negative 指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_full_paired_p2 as p2  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402


def main():
    with open(os.path.join(p2.OUT, "dart_cycle_full_paired_p2.json")) as f:
        results = json.load(f)
    counts = {"fold_seeds": 0, "methods": 0, "paired_scores": 0}
    max_error = 0.0
    for target in p2.external.TARGETS:
        for seed in p2.SEEDS:
            saved = np.load(p2.unified_score_path(target, seed))
            entry = results["folds"][target]["seeds"][str(seed)]
            for method, prefix in (("full_dart", "full"), ("raw_cycle_residual", "raw")):
                scores, cal, tau = saved[f"{prefix}_test"], saved[f"{prefix}_cal"], saved[f"{prefix}_threshold"]
                assert np.isfinite(scores).all() and np.isfinite(cal).all()
                assert np.isclose(conformal_tau(cal), tau)
                recomputed = p2.add_operating_metrics(saved["y"], scores, tau)
                for key, value in recomputed.items():
                    if isinstance(value, (float, int)):
                        assert np.isclose(value, entry[method][key])
                max_error = max(max_error, abs(recomputed["AUROC"] - entry[method]["AUROC"]))
                counts["methods"] += 1
            raw = np.load(p2.p0.score_path(target, seed, "residual_lqc"))
            assert np.allclose(saved["raw_test"], raw["test"])
            assert np.allclose(saved["raw_cal"], raw["cal"])
            if seed in p2.previous.SEEDS:
                full = np.load(p2.previous.score_path("arf_current", target, "full", seed))
                assert np.allclose(saved["full_test"], full["max_test"])
                assert np.allclose(saved["full_cal"], full["max_cal"])
            counts["fold_seeds"] += 1
            counts["paired_scores"] += len(saved["y"])
    recomputed = p2.summarize(results)
    for method in p2.METHODS:
        assert np.allclose(recomputed[method]["macro_AUROC_per_seed"],
                           results["summary"][method]["macro_AUROC_per_seed"])
        assert np.isclose(recomputed[method]["mean"], results["summary"][method]["mean"])
    report = {"counts": counts, "max_AUROC_error": max_error,
              "raw_P0_scores_replicated": True, "archived_full_scores_replicated": True,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(p2.OUT, "cycle_full_paired_p2_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
