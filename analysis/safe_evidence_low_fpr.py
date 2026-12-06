"""SAFE 在五 codec 与七家族上的低 FPR 配对诊断。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import qs_seven_low_fpr as low  # noqa: E402
from analysis import safe_evidence_p0 as p0  # noqa: E402
from analysis import safe_evidence_seven as seven  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_low_fpr")


def group_entries(group, seed):
    if group == "codec":
        return {label: np.load(os.path.join(p0.OUT, f"scores_{label}_seed{seed}.npz"))
                for label in p0.LABELS}
    return {target: np.load(os.path.join(seven.OUT, f"scores_{target}_seed{seed}.npz"))
            for target in seven.TARGETS}


def evaluate_group(group, seeds):
    raw = {method: {str(level): [] for level in low.LEVELS} for method in ("safe", "dou", "qs")}
    comparisons = {baseline: {} for baseline in ("dou", "qs")}
    for seed in seeds:
        saved = group_entries(group, seed)
        for data in saved.values():
            for method in raw:
                values = low.tpr_levels(data["y"], data[method])
                for level, value in zip(low.LEVELS, values):
                    raw[method][str(level)].append(float(value))
        for baseline in comparisons:
            per_gen = {case: (data["y"], data["safe"], data[baseline]) for case, data in saved.items()}
            delta, interval = paired_boot_macro_fast(per_gen, n_boot=2000, seed=291000 + seed)
            tpr = low.paired_tpr_bootstrap(per_gen, n_boot=1000, seed=292000 + seed)
            comparisons[baseline][str(seed)] = {"AUROC": {"mean": delta, "CI95": interval}, "TPR": tpr}
    raw_summary = {method: {f"TPR@{float(level) * 100:g}%FPR": float(np.mean(values))
                            for level, values in levels.items()} for method, levels in raw.items()}
    comparison_summary = {}
    for baseline, rows in comparisons.items():
        summary = {"AUROC_mean_delta": float(np.mean([row["AUROC"]["mean"] for row in rows.values()])),
                   "AUROC_positive_CI_seeds": sum(row["AUROC"]["CI95"][0] > 0 for row in rows.values()),
                   "AUROC_negative_CI_seeds": sum(row["AUROC"]["CI95"][1] < 0 for row in rows.values())}
        for level in low.LEVELS:
            entries = [row["TPR"][str(level)] for row in rows.values()]
            summary[f"TPR@{level * 100:g}%FPR"] = {
                "mean_delta": float(np.mean([entry["mean"] for entry in entries])),
                "positive_CI_seeds": sum(entry["CI95"][0] > 0 for entry in entries),
                "negative_CI_seeds": sum(entry["CI95"][1] < 0 for entry in entries)}
        comparison_summary[baseline] = summary
    return {"raw": raw_summary, "comparisons": {"seeds": comparisons, "summary": comparison_summary}}


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {"protocol": "same saved scores; paired macro bootstrap; ROC recomputed per resample",
                          "TPR_bootstrap": 1000, "AUROC_bootstrap": 2000,
                          "note": "diagnostic only; no threshold or weight selection"},
               "codec": evaluate_group("codec", p0.SEEDS),
               "seven": evaluate_group("seven", seven.SEEDS)}
    with open(os.path.join(OUT, "safe_evidence_low_fpr.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"codec": results["codec"]["raw"], "seven": results["seven"]["raw"],
                      "codec_comparisons": results["codec"]["comparisons"]["summary"],
                      "seven_comparisons": results["seven"]["comparisons"]["summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
