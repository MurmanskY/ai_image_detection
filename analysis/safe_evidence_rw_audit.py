"""独立复核 SAFE-RW 源权重、冻结分数、AUROC 与配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import safe_evidence_rw as experiment  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = experiment.OUT


def main():
    source = json.load(open(os.path.join(OUT, "safe_evidence_rw_source.json")))
    archived = json.load(open(os.path.join(OUT, "safe_evidence_rw.json")))
    max_weight_error = max_score_error = max_auroc_error = max_delta_error = 0.0
    source_count = score_count = interval_count = 0
    for seed, expected in source["seeds"].items():
        data = np.load(os.path.join(OUT, f"source_seed{seed}.npz"))
        evalues = data["evalues"]
        grid = np.linspace(0, 1, 101)
        wealth = np.log(grid[:, None, None] * evalues[0][None]
                        + (1 - grid[:, None, None]) * evalues[1][None]).mean(axis=2)
        worst = wealth.min(axis=1)
        candidates = np.flatnonzero(np.isclose(worst, worst.max(), rtol=0, atol=1e-12))
        index = candidates[np.argmin(np.abs(grid[candidates] - 0.5))]
        assert np.isclose(grid[index], expected["dou_weight"])
        assert np.allclose(wealth[index], expected["source_log_wealth"])
        assert np.isclose(worst[index], expected["worst_log_wealth"])
        radius = 0.5 * np.log(len(data["qs_cal"]) + 1) * np.sqrt(
            np.log(2 * 101 * 3 / 0.05) / (2 * evalues.shape[-1]))
        assert np.isclose(radius, expected["log_wealth_generalization_radius"])
        max_weight_error = max(max_weight_error, abs(grid[index] - expected["dou_weight"]))
        source_count += 1
    for group in ("codec", "seven", "v2_original", "v2_v2"):
        seeds, cases, path_for = experiment.cases_for(group)
        for seed in seeds:
            weight = source["seeds"][str(seed)]["dou_weight"]
            entries = {}
            for case in cases:
                original = np.load(path_for(case, seed))
                rw = weight * original["e_dou"] + (1 - weight) * original["e_qs"]
                saved = np.load(os.path.join(OUT, f"rw_{group}_{case}_seed{seed}.npz"))
                assert np.allclose(saved["rw"], rw)
                max_score_error = max(max_score_error, float(np.max(np.abs(saved["rw"] - rw))))
                y = original["y"]
                for method, values in (("SAFE-RW", rw), ("SAFE", original["safe"]), ("DoU", original["dou"])):
                    auroc = float(roc_auc_score(y, values))
                    expected = archived["groups"][group]["seeds"][str(seed)]["per_case"][case][method]
                    assert np.isclose(auroc, expected)
                    max_auroc_error = max(max_auroc_error, abs(auroc - expected))
                entries[case] = (y, rw, original["safe"], original["dou"])
                score_count += 1
            for index, method in ((1, "SAFE-RW"), (2, "SAFE"), (3, "DoU")):
                macro = float(np.mean([roc_auc_score(entry[0], entry[index]) for entry in entries.values()]))
                expected = archived["groups"][group]["seeds"][str(seed)][method]
                assert np.isclose(macro, expected)
                max_auroc_error = max(max_auroc_error, abs(macro - expected))
            for name, baseline_index, offset in (("RW_minus_SAFE", 2, 301000), ("RW_minus_DoU", 3, 302000)):
                delta, interval = paired_boot_macro_fast(
                    {case: (entry[0], entry[1], entry[baseline_index]) for case, entry in entries.items()},
                    n_boot=2000, seed=offset + seed)
                expected = archived["groups"][group]["seeds"][str(seed)][name]
                assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
                max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
                interval_count += 1
        for method in ("SAFE-RW", "SAFE", "DoU"):
            mean = float(np.mean([archived["groups"][group]["seeds"][str(seed)][method] for seed in seeds]))
            assert np.isclose(mean, archived["groups"][group]["summary"][method]["macro_mean"])
    decision = archived["decision"]
    go = bool(decision["codec_RW_minus_SAFE"] >= 0.005
              and decision["codec_worst_RW_minus_SAFE"] >= -0.005
              and decision["seven_RW_minus_SAFE"] >= -0.005
              and decision["v2_RW_minus_DoU"] >= -0.005
              and decision["v2_CI_noninferior_seeds"] >= 4)
    assert go == archived["decision"]["GO"]
    report = {"source_archives": source_count, "score_archives": score_count,
              "paired_intervals_recomputed": interval_count, "max_weight_error": max_weight_error,
              "max_score_error": max_score_error, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "safe_evidence_rw_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
