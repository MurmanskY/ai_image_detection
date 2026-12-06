"""独立复核 SAFE P0 的 conformal p/e-value、AUROC 和配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import safe_evidence_p0 as experiment  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = experiment.OUT


def main():
    archived = json.load(open(os.path.join(OUT, "safe_evidence_p0.json")))
    max_p_error = max_safe_error = max_auroc_error = max_delta_error = 0.0
    score_count = interval_count = 0
    for seed in experiment.SEEDS:
        entries = {}
        for label in experiment.LABELS:
            saved = np.load(os.path.join(OUT, f"scores_{label}_seed{seed}.npz"))
            dou_data, qs_data = [np.load(path) for path in experiment.paths(label, seed)]
            recomputed_p = []
            for data in (dou_data, qs_data):
                cal, test = data["cal"], data["test"]
                pvalues = (1 + (cal[None, :] >= test[:, None]).sum(axis=1)) / (len(cal) + 1)
                recomputed_p.append(pvalues)
            safe = 0.5 * (0.5 * recomputed_p[0]**-0.5 + 0.5 * recomputed_p[1]**-0.5)
            assert np.allclose(saved["p_dou"], recomputed_p[0])
            assert np.allclose(saved["p_qs"], recomputed_p[1])
            assert np.allclose(saved["safe"], safe)
            max_p_error = max(max_p_error, float(np.max(np.abs(saved["p_dou"] - recomputed_p[0]))),
                              float(np.max(np.abs(saved["p_qs"] - recomputed_p[1]))))
            max_safe_error = max(max_safe_error, float(np.max(np.abs(saved["safe"] - safe))))
            y = dou_data["y"]
            assert np.array_equal(saved["y"], y)
            for method, values in (("SAFE", safe), ("DoU", dou_data["test"]), ("QS", qs_data["test"])):
                auroc = float(roc_auc_score(y, values))
                expected = archived["seeds"][str(seed)]["per_codec"][label][method]["AUROC"]
                assert np.isclose(auroc, expected)
                max_auroc_error = max(max_auroc_error, abs(auroc - expected))
            entries[label] = (y, safe, dou_data["test"], qs_data["test"])
            score_count += 1
        for index, method in ((1, "SAFE"), (2, "DoU"), (3, "QS")):
            macro = float(np.mean([roc_auc_score(entry[0], entry[index]) for entry in entries.values()]))
            expected = archived["seeds"][str(seed)][method]["macro_AUROC"]
            assert np.isclose(macro, expected)
            max_auroc_error = max(max_auroc_error, abs(macro - expected))
        for name, baseline_index, bootstrap_seed in (
                ("SAFE_minus_DoU", 2, 251200 + seed), ("SAFE_minus_QS", 3, 252200 + seed)):
            delta, interval = paired_boot_macro_fast(
                {label: (entry[0], entry[1], entry[baseline_index]) for label, entry in entries.items()},
                n_boot=2000, seed=bootstrap_seed)
            expected = archived["seeds"][str(seed)][name]
            assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
            max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
            interval_count += 1
    for method in ("SAFE", "DoU", "QS"):
        for label in experiment.LABELS:
            mean = float(np.mean([archived["seeds"][str(seed)]["per_codec"][label][method]["AUROC"]
                                  for seed in experiment.SEEDS]))
            assert np.isclose(mean, archived["summary"][method]["per_codec"][label])
        macro = float(np.mean([archived["seeds"][str(seed)][method]["macro_AUROC"]
                               for seed in experiment.SEEDS]))
        assert np.isclose(macro, archived["summary"][method]["macro_mean"])
        assert np.isclose(min(archived["summary"][method]["per_codec"].values()),
                          archived["summary"][method]["worst_codec"])
    decision = archived["decision"]
    go = bool(decision["mean_SAFE_minus_DoU"] >= -0.005
              and archived["summary"]["SAFE"]["worst_codec"] >= decision["best_expert_worst_codec"] + 0.01
              and decision["CI_noninferior_seeds"] >= 3)
    assert go == archived["decision"]["GO"]
    report = {"score_archives": score_count, "paired_intervals_recomputed": interval_count,
              "max_pvalue_error": max_p_error, "max_SAFE_error": max_safe_error,
              "max_AUROC_error": max_auroc_error, "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
