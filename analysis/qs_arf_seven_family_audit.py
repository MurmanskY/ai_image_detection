"""独立复算 QS 七家族指标和分位数尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(seven.OUT, "qs_arf_seven_family.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for seed in seven.SEEDS:
        for target in seven.TARGETS:
            for method in seven.METHODS:
                saved = np.load(seven.score_path(target, method, seed))
                archived = results["seeds"][str(seed)][target][method]
                assert len(saved["cal"]) == 200 and len(saved["test"]) == 400
                assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                assert tuple(saved["models"]) == seven.external.available_models(target)
                tau = conformal_tau(saved["cal"])
                assert np.isclose(tau, saved["threshold"])
                recomputed = metric(saved["y"], saved["test"], 300, tau)
                real, fake = saved["test"][:300], saved["test"][300:]
                fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                recomputed.update({
                    "FPR_one_sided_95_upper": wilson_interval(fp, 300, z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 100,
                })
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                counts += 1
            info = results["seeds"][str(seed)][target]["adapters"]["fusion_quantile_gate"]
            assert info["real_test_correction_tail"] <= info["disagreement_bound"] + 1e-12
    recomputed = seven.summarize(results)
    for method in seven.METHODS:
        assert np.allclose(recomputed[method]["macro_AUROC_per_seed"],
                           results["summary"][method]["macro_AUROC_per_seed"])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "quantile_tail_bounds_checked": True, "summary_recomputed": True,
              "passed": True}
    with open(os.path.join(seven.OUT, "qs_arf_seven_family_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
