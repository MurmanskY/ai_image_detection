"""独立复算 ACDD 指标、验证回退和与语义 baseline 的配对结果。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_univfd as previous  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(acdd.OUT, "coverage_dropout_semantic_provenance.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for seed in acdd.SEEDS:
        for method in acdd.METHODS:
            saved = np.load(acdd.score_path(method, seed))
            archived = results["seeds"][str(seed)][method]
            n_real = acdd.protocol.N_TEST_REAL
            assert len(saved["cal"]) == acdd.protocol.N_CAL
            assert len(saved["test"]) == n_real + acdd.protocol.N_FAKE
            assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
            tau = conformal_tau(saved["cal"])
            assert np.isclose(tau, saved["threshold"])
            recomputed = metric(saved["y"], saved["test"], n_real, tau)
            real, fake = saved["test"][:n_real], saved["test"][n_real:]
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            recomputed.update({
                "FPR_one_sided_95_upper": wilson_interval(fp, n_real, z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
            })
            for key, value in recomputed.items():
                assert np.allclose(value, archived[key])
            max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
            counts += 1
        for method, info in results["seeds"][str(seed)]["adapters"].items():
            assert info["best_val_AP"] >= info["initial_val_AP"]
            if method == "fusion_quantile_gate":
                assert info["real_test_correction_tail"] <= info["disagreement_bound"] + 1e-12
    recomputed = acdd.summarize(results)
    for method in acdd.METHODS:
        assert np.allclose(recomputed[method]["AUROC_per_seed"],
                           results["summary"][method]["AUROC_per_seed"])
    with open(os.path.join(previous.OUT, "cycle_arf_val_univfd.json")) as f:
        old = json.load(f)
    report = {
        "scores": counts, "max_AUROC_error": max_error,
        "validation_fallback_checked": True, "quantile_tail_bounds_checked": True,
        "summary_recomputed": True,
        "archived_semantic_AUROC": old["summary"]["univfd_unknown_darg"]["mean"],
        "current_semantic_AUROC": results["summary"]["semantic"]["mean"],
        "passed": True,
    }
    with open(os.path.join(acdd.OUT, "coverage_dropout_semantic_provenance_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
