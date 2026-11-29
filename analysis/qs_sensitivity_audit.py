"""独立复算 QS 敏感性实验的指标与修正尾部界。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(sensitivity.OUT, "qs_sensitivity.json")) as f:
        results = json.load(f)
    settings = {setting["name"]: setting for setting in sensitivity.SETTINGS}
    counts, max_error = 0, 0.0
    for seed in sensitivity.SEEDS:
        for method in sensitivity.METHODS:
            saved = np.load(sensitivity.score_path(method, seed))
            archived = results["seeds"][str(seed)][method]
            assert len(saved["cal"]) == 3000 and len(saved["test"]) == 3500
            assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
            tau = conformal_tau(saved["cal"])
            assert np.isclose(tau, saved["threshold"])
            recomputed = metric(saved["y"], saved["test"], 2500, tau)
            real, fake = saved["test"][:2500], saved["test"][2500:]
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            recomputed.update({
                "FPR_one_sided_95_upper": wilson_interval(fp, 2500, z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 1000,
            })
            for key, value in recomputed.items():
                assert np.allclose(value, archived[key])
            max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
            counts += 1
            if method != "semantic":
                tau_param = settings[method]["tau"]
                tail = archived["diagnostics"]["real_test_correction_tail"]
                assert tail <= archived["diagnostics"]["disagreement_bound"] + 1e-12
                assert np.isclose(tau_param, settings[method]["tau"])
    recomputed = sensitivity.summarize(results)
    for method in sensitivity.METHODS:
        assert np.allclose(recomputed[method]["AUROC_per_seed"],
                           results["summary"][method]["AUROC_per_seed"])
    report = {"scores": counts, "max_AUROC_error": max_error,
              "quantile_tail_bounds_checked": True, "summary_recomputed": True,
              "passed": True}
    with open(os.path.join(sensitivity.OUT, "qs_sensitivity_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
