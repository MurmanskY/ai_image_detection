"""独立复算全部 bank 子集指标和 paired-addition 汇总。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_rar_bank_coverage as coverage  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(coverage.OUT, "cycle_rar_bank_coverage.json")) as f:
        results = json.load(f)
    counts = {"seeds": 0, "bank_evaluations": 0, "score_arrays": 0}
    max_error = 0.0
    for seed in coverage.SEEDS:
        cache = dict(np.load(coverage.cache_path(seed)))
        cal_idx, test_idx = cache["cal_idx"], cache["test_idx"]
        assert not np.intersect1d(cal_idx, test_idx).size
        counts["score_arrays"] += len(cache) - 2
        for target in coverage.conditions.base.TARGETS:
            for method in coverage.METHODS:
                for bank in coverage.all_banks():
                    name = coverage.bank_name(bank)
                    cal = np.max(np.stack([
                        cache[f"{method}::{model}::ImageNet_real"][cal_idx] for model in bank], axis=1), axis=1)
                    real = np.max(np.stack([
                        cache[f"{method}::{model}::ImageNet_real"][test_idx] for model in bank], axis=1), axis=1)
                    fake = np.max(np.stack([
                        cache[f"{method}::{model}::{target}"] for model in bank], axis=1), axis=1)
                    tau = conformal_tau(cal)
                    y = np.array([0] * 500 + [1] * 300)
                    recomputed = metric(y, np.concatenate([real, fake]), 500, tau)
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    recomputed.update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, 500, z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 300,
                    })
                    archived = results["seeds"][str(seed)][target][method][name]
                    for key, value in recomputed.items():
                        assert np.allclose(value, archived[key])
                    max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                    counts["bank_evaluations"] += 1
        counts["seeds"] += 1
    recomputed = coverage.summarize(results)
    for target in recomputed:
        for method in coverage.METHODS:
            for added, by_size in recomputed[target][method]["paired_addition"].items():
                for size, values in by_size.items():
                    assert np.isclose(values["mean_delta_AUROC"],
                                      results["summary"][target][method]["paired_addition"][added][size]["mean_delta_AUROC"])
    report = {"counts": counts, "max_AUROC_error": max_error,
              "paired_addition_recomputed": True, "passed": True}
    with open(os.path.join(coverage.OUT, "cycle_rar_bank_coverage_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
