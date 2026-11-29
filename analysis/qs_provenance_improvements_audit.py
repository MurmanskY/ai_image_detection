"""独立复算 QS 改进实验的指标与分位数尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_provenance_improvements as improvements  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(improvements.OUT, "qs_provenance_improvements.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for seed in improvements.SEEDS:
        for target in improvements.TARGETS:
            for method in improvements.METHODS:
                saved = np.load(improvements.score_path(target, method, seed))
                archived = results["seeds"][str(seed)][target][method]
                assert len(saved["cal"]) == 500 and len(saved["test"]) == 800
                assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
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
                counts += 1
            for info in results["seeds"][str(seed)][target]["variants"].values():
                assert info["best_val_AP"] >= info["initial_val_AP"]
                assert info["real_test_correction_tail"] <= info["disagreement_bound"] + 1e-12
    recomputed = improvements.summarize(results)
    for method in improvements.METHODS:
        assert np.allclose(recomputed[method]["macro_AUROC_per_seed"],
                           results["summary"][method]["macro_AUROC_per_seed"])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "validation_fallback_checked": True, "quantile_tail_bounds_checked": True,
              "summary_recomputed": True, "passed": True}
    with open(os.path.join(improvements.OUT, "qs_provenance_improvements_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
