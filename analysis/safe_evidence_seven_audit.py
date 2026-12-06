"""独立复核 SAFE 七家族的 e-value、宏平均和配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dou_official as dou  # noqa: E402
from analysis import qs_arf_seven_family as seven  # noqa: E402
from analysis import safe_evidence_seven as experiment  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = experiment.OUT


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_seven.json")))
    max_safe_error = max_auroc_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for seed in experiment.SEEDS:
        entries = {}
        for target in experiment.TARGETS:
            dou_data = np.load(os.path.join(dou.OUT, "seven", f"evaluation_{target}_seed{seed}.npz"))
            qs_data = np.load(seven.score_path(target, "fusion_quantile_gate", seed))
            pvalues = [(1 + (data["cal"][None, :] >= data["test"][:, None]).sum(axis=1))
                       / (len(data["cal"]) + 1) for data in (dou_data, qs_data)]
            safe = 0.5 * (0.5 * pvalues[0]**-0.5 + 0.5 * pvalues[1]**-0.5)
            saved = np.load(os.path.join(OUT, f"scores_{target}_seed{seed}.npz"))
            assert np.allclose(saved["p_dou"], pvalues[0]) and np.allclose(saved["p_qs"], pvalues[1])
            assert np.allclose(saved["safe"], safe)
            max_safe_error = max(max_safe_error, float(np.max(np.abs(saved["safe"] - safe))))
            y = dou_data["y"]
            for method, values in (("SAFE", safe), ("DoU", dou_data["test"]), ("QS", qs_data["test"])):
                auroc = float(roc_auc_score(y, values))
                expected = archived["seeds"][str(seed)]["per_target"][target][method]
                assert np.isclose(auroc, expected)
                max_auroc_error = max(max_auroc_error, abs(auroc - expected))
            entries[target] = (y, safe, dou_data["test"], qs_data["test"])
            archive_count += 1
        for index, method in ((1, "SAFE"), (2, "DoU"), (3, "QS")):
            macro = float(np.mean([roc_auc_score(entry[0], entry[index]) for entry in entries.values()]))
            expected = archived["seeds"][str(seed)][method]
            assert np.isclose(macro, expected)
            max_auroc_error = max(max_auroc_error, abs(macro - expected))
        for name, baseline_index, bootstrap_seed in (
                ("SAFE_minus_DoU", 2, 261200 + seed), ("SAFE_minus_QS", 3, 262200 + seed)):
            delta, interval = paired_boot_macro_fast(
                {target: (entry[0], entry[1], entry[baseline_index]) for target, entry in entries.items()},
                n_boot=2000, seed=bootstrap_seed)
            expected = archived["seeds"][str(seed)][name]
            assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
            max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
            interval_count += 1
    for method in ("SAFE", "DoU", "QS"):
        for target in experiment.TARGETS:
            mean = float(np.mean([archived["seeds"][str(seed)]["per_target"][target][method]
                                  for seed in experiment.SEEDS]))
            assert np.isclose(mean, archived["summary"][method]["per_target"][target])
        macro = float(np.mean([archived["seeds"][str(seed)][method] for seed in experiment.SEEDS]))
        assert np.isclose(macro, archived["summary"][method]["macro_mean"])
    decision = archived["decision"]
    go = bool(decision["mean_SAFE_minus_DoU"] >= -0.005
              and decision["CI_noninferior_seeds"] >= 4 and decision["noninferior_targets"] >= 5)
    assert go == archived["decision"]["GO"]
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "max_SAFE_error": max_safe_error, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_seven_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
