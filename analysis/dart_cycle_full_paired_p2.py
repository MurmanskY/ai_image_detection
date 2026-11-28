"""P2：Full DART 与 Raw Cycle Residual 的统一 9-seed 严格配对。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_condition_p0 as p0  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_full_residual_comparison as previous  # noqa: E402
from analysis import dart_interaction_p0 as interaction  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast as paired_boot_macro  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_full_paired_p2")
SEEDS = tuple(int(x) for x in os.environ.get("DART_CYCLE_P2_SEEDS", ",".join(map(str, range(9)))).split(","))
METHODS = ("full_dart", "raw_cycle_residual")
BOOTSTRAPS = int(os.environ.get("DART_CYCLE_P2_BOOTSTRAPS", "1000"))


def unified_score_path(target, seed):
    return os.path.join(OUT, f"scores_{target}_seed{seed}.npz")


def new_full_score_path(protocol, target, method, seed):
    return os.path.join(OUT, f"full_{protocol}_{target}_{method}_seed{seed}.npz")


def add_operating_metrics(y, scores, tau, n_real=external.N_TEST_REAL):
    false_positives = int((scores[:n_real] > tau).sum())
    false_negatives = int((scores[n_real:] <= tau).sum())
    return {
        **metric(y, scores, n_real, tau),
        "FPR_one_sided_95_upper": wilson_interval(false_positives, n_real, z=1.6448536269514722)[1],
        "TPR_at_conformal_threshold": float(1.0 - false_negatives / (len(scores) - n_real)),
        "false_negatives": false_negatives, "n_fake": len(scores) - n_real,
    }


def archive_pair(target, seed, full, raw):
    y = raw["y"]
    assert np.array_equal(y, full["y"])
    assert np.array_equal(raw["models"], full["models"])
    values = {
        "y": y, "models": raw["models"],
        "full_test": full["max_test"], "full_cal": full["max_cal"],
        "full_threshold": full["max_threshold"],
        "raw_test": raw["test"], "raw_cal": raw["cal"], "raw_threshold": raw["threshold"],
    }
    np.savez(unified_score_path(target, seed), **values)
    return {
        "full_dart": add_operating_metrics(y, values["full_test"], values["full_threshold"]),
        "raw_cycle_residual": add_operating_metrics(y, values["raw_test"], values["raw_threshold"]),
    }


def summarize(results):
    summary = {}
    for method in METHODS:
        per_seed = []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        operating_tpr, fprs, wilson_upper, fn = [], [], [], []
        per_target = {target: [] for target in external.TARGETS}
        for seed in SEEDS:
            entries = [results["folds"][target]["seeds"][str(seed)][method]
                       for target in external.TARGETS]
            per_seed.append(float(np.mean([x["AUROC"] for x in entries])))
            for target, entry in zip(external.TARGETS, entries):
                per_target[target].append(entry["AUROC"])
            fprs.extend(x["FPR"] for x in entries)
            wilson_upper.extend(x["FPR_one_sided_95_upper"] for x in entries)
            operating_tpr.extend(x["TPR_at_conformal_threshold"] for x in entries)
            fn.extend(x["false_negatives"] for x in entries)
            for level in tprs:
                tprs[level].extend(x[f"TPR@{level}%FPR"] for x in entries)
        summary[method] = {
            "macro_AUROC_per_seed": per_seed, "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed, ddof=1)),
            "per_target_mean_AUROC": {target: float(np.mean(values))
                                      for target, values in per_target.items()},
            "FPR_mean": float(np.mean(fprs)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_one_sided_95_upper": max(wilson_upper),
            "TPR_at_conformal_threshold": float(np.mean(operating_tpr)),
            "false_negative_range_per_100_fake": [min(fn), max(fn)],
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    return summary


def paired_tests():
    output = {}
    for seed in SEEDS:
        paired = {}
        for target in external.TARGETS:
            saved = np.load(unified_score_path(target, seed))
            paired[target] = (saved["y"], saved["raw_test"], saved["full_test"])
        delta, interval = paired_boot_macro(paired, n_boot=BOOTSTRAPS, seed=51000 + seed)
        output[str(seed)] = {"raw_minus_full_bootstrap": delta, "CI95": interval}
    return output


def decision(results, paired):
    full = results["summary"]["full_dart"]
    raw = results["summary"]["raw_cycle_residual"]
    deltas = [a - b for a, b in zip(raw["macro_AUROC_per_seed"], full["macro_AUROC_per_seed"])]
    positive = [paired[str(seed)]["CI95"][0] > 0 for seed in SEEDS]
    criteria = {
        "mean_raw_minus_full>0": bool(np.mean(deltas) > 0),
        "at_least_8_of_9_paired_CI_positive": bool(sum(positive) >= min(8, len(SEEDS))),
        "TPR@5_noninferior_by_0.005": bool(raw["TPR@5%FPR"] >= full["TPR@5%FPR"] - 0.005),
        "max_FPR<=10%": bool(raw["FPR_range"][1] <= 0.10),
    }
    return {"mean_raw_minus_full": float(np.mean(deltas)),
            "paired_seed_delta_CI95": p0.mean_ci(deltas),
            "positive_paired_bootstrap_CI_seeds": int(sum(positive)),
            "criteria": criteria, "stable_example_advantage": bool(all(criteria.values()))}


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {
        "seeds": SEEDS, "targets": external.TARGETS, "methods": METHODS,
        "aggregation": "max", "paired_bootstraps": BOOTSTRAPS,
        "protocol": "same 9 seeds, real/fake splits, fixed test images, preprocessing and model bank",
        "information": "Raw fits only real reference/selection/calibration; Full additionally uses DARG fake train/validation labels",
        "reused_full_seeds": tuple(seed for seed in SEEDS if seed in previous.SEEDS),
        "example": True, "example_scope": "ARForensics seven-family fixed example, not full 84k",
    }, "folds": {target: {"seeds": {}} for target in external.TARGETS}}
    missing_seeds = tuple(seed for seed in SEEDS if seed not in previous.SEEDS)
    arf = darg = None
    if missing_seeds:
        arf = interaction.source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
        darg = interaction.source.torch_load(os.path.join(interaction.source.family.OUT, "packed_cycle.pt"))
        interaction.METHODS = ("full",)
        interaction.score_path = new_full_score_path
    for seed in SEEDS:
        for target in external.TARGETS:
            if seed in previous.SEEDS:
                full = np.load(previous.score_path("arf_current", target, "full", seed))
            else:
                interaction.evaluate_fold("arf_current", target, seed, arf, darg)
                full = np.load(new_full_score_path("arf_current", target, "full", seed))
            raw = np.load(p0.score_path(target, seed, "residual_lqc"))
            results["folds"][target]["seeds"][str(seed)] = archive_pair(target, seed, full, raw)
            print(f"seed={seed} target={target} "
                  f"full={results['folds'][target]['seeds'][str(seed)]['full_dart']['AUROC']:.4f} "
                  f"raw={results['folds'][target]['seeds'][str(seed)]['raw_cycle_residual']['AUROC']:.4f}", flush=True)
        with open(os.path.join(OUT, "dart_cycle_full_paired_p2_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired_raw_vs_full"] = paired_tests()
    results["decision"] = decision(results, results["paired_raw_vs_full"])
    with open(os.path.join(OUT, "dart_cycle_full_paired_p2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
