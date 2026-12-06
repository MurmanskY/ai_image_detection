"""独立复核 SAFE ImageNetV2 的 e-value、AUROC 和配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_external_real_v2 as v2  # noqa: E402
from analysis import safe_evidence_v2 as experiment  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = experiment.OUT


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_v2.json")))
    max_safe_error = max_auroc_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for seed in experiment.SEEDS:
        for calibration in ("original", "v2"):
            dou_data = np.load(os.path.join(dou.OUT, "v2", f"evaluation_{calibration}_seed{seed}.npz"))
            qs_data = np.load(v2.score_path("quantile", calibration, seed))
            pvalues = [(1 + (data["cal"][None, :] >= data["test"][:, None]).sum(axis=1))
                       / (len(data["cal"]) + 1) for data in (dou_data, qs_data)]
            safe = 0.5 * (0.5 * pvalues[0]**-0.5 + 0.5 * pvalues[1]**-0.5)
            saved = np.load(os.path.join(OUT, f"scores_{calibration}_seed{seed}.npz"))
            assert np.allclose(saved["safe"], safe)
            max_safe_error = max(max_safe_error, float(np.max(np.abs(saved["safe"] - safe))))
            y = dou_data["y"]
            for method, values in (("SAFE", safe), ("DoU", dou_data["test"]), ("QS", qs_data["test"])):
                auroc = float(roc_auc_score(y, values))
                expected = archived["seeds"][str(seed)][calibration][method]["AUROC"]
                assert np.isclose(auroc, expected)
                max_auroc_error = max(max_auroc_error, abs(auroc - expected))
            for name, baseline, bootstrap_seed in (
                    ("SAFE_minus_DoU", dou_data["test"], (271200 if calibration == "original" else 272200) + seed),
                    ("SAFE_minus_QS", qs_data["test"], (271200 if calibration == "original" else 272200) + seed)):
                delta, interval = paired_boot_macro_fast(
                    {"V2": (y, safe, baseline)}, n_boot=2000, seed=bootstrap_seed)
                expected = archived["seeds"][str(seed)][calibration][name]
                assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
                max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
                interval_count += 1
            archive_count += 1
    for calibration in ("original", "v2"):
        for method in ("SAFE", "DoU", "QS"):
            mean = float(np.mean([archived["seeds"][str(seed)][calibration][method]["AUROC"]
                                  for seed in experiment.SEEDS]))
            assert np.isclose(mean, archived["summary"][calibration][method])
    decision = archived["decision"]
    go = bool(decision["V2_mean_SAFE_minus_DoU"] >= -0.005
              and decision["V2_CI_noninferior_seeds"] >= 4)
    assert go == archived["decision"]["GO"]
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "max_SAFE_error": max_safe_error, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_v2_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
