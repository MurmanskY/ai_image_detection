"""P1：七家族 9-seed 条件均值—方差消融，固定 Max 和独立校准。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)
os.environ.setdefault("DART_N_REAL", "1000")
os.environ.setdefault("DART_REF_REAL", "300")
os.environ.setdefault("DART_SELECT_REAL", "200")
os.environ.setdefault("DART_CAL_REAL", "200")

from analysis import dart_cycle_condition_p0 as p0  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_source_control_p0 as source  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast as paired_boot_macro  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_mean_variance import MeanVarianceResidualizer  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_mean_variance_p1")
SEEDS = tuple(int(x) for x in os.environ.get("DART_CYCLE_P1_SEEDS", ",".join(map(str, range(9)))).split(","))
METHOD_SPECS = {
    "M1_ridge_global_mad": ("ridge", "global_mad"),
    "M2_ridge_conditional_mad": ("ridge", "conditional_mad"),
    "M3_ridge_conditional_variance": ("ridge", "conditional_variance"),
    "M4_ridge_conditional_quantile": ("ridge", "conditional_quantile"),
    "M5_nonlinear_conditional_variance": ("nonlinear", "conditional_variance"),
}
METHODS = tuple(METHOD_SPECS)
BOOTSTRAPS = int(os.environ.get("DART_CYCLE_P1_BOOTSTRAPS", "1000"))


def score_path(target, seed, method):
    return os.path.join(OUT, f"scores_{target}_{method}_seed{seed}.npz")


def image_scores(model, images, indices):
    return np.asarray([model.image_score(images[i]) for i in indices])


def bank_scores(residualizers, bank, data, cal_idx, test_idx, fake_test):
    real_cal, real_test, fake_scores = [], [], []
    for model in bank:
        residualizer = residualizers[model]
        real_images = data[model]["real", "arf"]
        fake_images = data[model]["target", "arf"]
        real_cal.append(image_scores(residualizer, real_images, cal_idx))
        real_test.append(image_scores(residualizer, real_images, test_idx))
        fake_scores.append(image_scores(residualizer, fake_images, fake_test))
    cal = np.max(np.stack(real_cal, axis=1), axis=1)
    test = np.concatenate([np.max(np.stack(real_test, axis=1), axis=1),
                           np.max(np.stack(fake_scores, axis=1), axis=1)])
    return test, cal


def summarize(results):
    summary = {}
    for method in METHODS:
        per_seed, fprs, wilson_upper = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        per_target = {target: [] for target in external.TARGETS}
        for seed in SEEDS:
            entries = [results["folds"][target]["seeds"][str(seed)]["metrics"][method]
                       for target in external.TARGETS]
            per_seed.append(float(np.mean([entry["AUROC"] for entry in entries])))
            for target, entry in zip(external.TARGETS, entries):
                per_target[target].append(entry["AUROC"])
            fprs.extend(entry["FPR"] for entry in entries)
            wilson_upper.extend(entry["FPR_CI95"][1] for entry in entries)
            for level in tprs:
                tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
        summary[method] = {
            "macro_AUROC_per_seed": per_seed, "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "cross_family_AUROC_std": float(np.std([np.mean(x) for x in per_target.values()])),
            "per_target_mean_AUROC": {target: float(np.mean(values))
                                      for target, values in per_target.items()},
            "FPR_mean": float(np.mean(fprs)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_Wilson_upper": max(wilson_upper),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    summary["diagnostics"] = {}
    for method in METHODS:
        entries = [seed_result["diagnostics"][method][model]
                   for fold in results["folds"].values() for seed_result in fold["seeds"].values()
                   for model in fold["bank"]]
        summary["diagnostics"][method] = {
            "selection_R2_mean": float(np.mean([x["selection_R2"] for x in entries])),
            "selection_R2_range": [min(x["selection_R2"] for x in entries),
                                   max(x["selection_R2"] for x in entries)],
            "scale_ratio_mean": float(np.mean([
                x["selection_scale_summary"]["mean_ratio_to_global_MAD"] for x in entries])),
            "scale_ratio_range": [min(x["selection_scale_summary"]["min_ratio_to_global_MAD"] for x in entries),
                                  max(x["selection_scale_summary"]["max_ratio_to_global_MAD"] for x in entries)],
        }
    return summary


def paired_tests():
    output = {}
    for method in METHODS[1:]:
        per_seed = {}
        for seed in SEEDS:
            paired = {}
            for target in external.TARGETS:
                candidate = np.load(score_path(target, seed, method))
                baseline = np.load(score_path(target, seed, "M1_ridge_global_mad"))
                paired[target] = (candidate["y"], candidate["test"], baseline["test"])
            delta, interval = paired_boot_macro(paired, n_boot=BOOTSTRAPS, seed=46000 + seed)
            per_seed[str(seed)] = {"candidate_minus_M1_bootstrap": delta, "CI95": interval}
        output[f"{method}_vs_M1"] = per_seed
    return output


def decisions(results, paired):
    summary = results["summary"]
    output = {}
    for method in METHODS[1:]:
        deltas = [a - b for a, b in zip(summary[method]["macro_AUROC_per_seed"],
                                        summary["M1_ridge_global_mad"]["macro_AUROC_per_seed"])]
        comparison = paired[f"{method}_vs_M1"]
        positive = [comparison[str(seed)]["CI95"][0] > 0 for seed in SEEDS]
        criteria = {
            "mean_delta>0.002": bool(np.mean(deltas) > 0.002),
            "at_least_8_of_9_paired_CI_positive": bool(sum(positive) >= min(8, len(SEEDS))),
            "TPR@5_noninferior_by_0.005": bool(summary[method]["TPR@5%FPR"] >=
                                               summary["M1_ridge_global_mad"]["TPR@5%FPR"] - 0.005),
            "max_FPR<=10%": bool(summary[method]["FPR_range"][1] <= 0.10),
        }
        output[method] = {"mean_paired_delta": float(np.mean(deltas)),
                          "paired_seed_delta_CI95": p0.mean_ci(deltas),
                          "positive_paired_bootstrap_CI_seeds": int(sum(positive)),
                          "criteria": criteria, "supported_vs_M1": bool(all(criteria.values()))}
    nonlinear_delta = (summary["M5_nonlinear_conditional_variance"]["mean"]
                       - summary["M3_ridge_conditional_variance"]["mean"])
    return {"comparisons": output,
            "primary_M3_GO": output["M3_ridge_conditional_variance"]["supported_vs_M1"],
            "M5_minus_M3_point_estimate": float(nonlinear_delta),
            "preregistration": "primary M3 vs M1; secondary M2/M4/M5; mean delta>.002; "
                               ">=8/9 CI positive; TPR@5 noninferior .005; max FPR<=.10"}


def replication_check():
    errors = []
    for target in external.TARGETS:
        for seed in SEEDS:
            current = np.load(score_path(target, seed, "M1_ridge_global_mad"))["test"]
            baseline = np.load(p0.score_path(target, seed, "residual_lqc"))["test"]
            errors.append(float(np.max(np.abs(current - baseline))))
    return max(errors)


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    arf = source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
    darg = source.torch_load(os.path.join(source.family.OUT, "packed_cycle.pt"))
    results = {"config": {
        "seeds": SEEDS, "methods": METHOD_SPECS, "targets": external.TARGETS,
        "aggregation": "max", "paired_bootstraps": BOOTSTRAPS,
        "protocol": "same P0 real reference/selection/calibration/test and fake test; real-only fits",
        "variance_target": "squared out-of-reference residual on independent real selection",
        "quantile_target": "median absolute out-of-reference residual on real selection / normal q0.75",
        "example": True, "example_scope": "ARForensics 1000 real / 250 fake per target; not 84k full evaluation",
    }, "folds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx, _, _, fake_test = external.fixed_splits(seed)
        for target in external.TARGETS:
            bank = external.available_models(target)
            data = {model: source.normalize_model(arf, darg, model, ("arf",), ref_idx, {}, target)
                    for model in bank}
            fold = results["folds"].setdefault(target, {"bank": bank, "seeds": {}})
            seed_result = {"metrics": {}, "diagnostics": {}}
            for method, (mean_model, scale_model) in METHOD_SPECS.items():
                residualizers = {}
                for model in bank:
                    reference = [data[model]["real", "arf"][i] for i in ref_idx]
                    selection = [data[model]["real", "arf"][i] for i in select_idx]
                    residualizers[model] = MeanVarianceResidualizer(
                        mean_model, scale_model, seed=seed).fit(reference, selection)
                test, cal = bank_scores(residualizers, bank, data, cal_idx, test_idx, fake_test)
                tau = conformal_tau(cal)
                y = np.array([0] * external.N_TEST_REAL + [1] * external.N_TEST_FAKE)
                seed_result["metrics"][method] = source.family.c2i.metric(
                    y, test, external.N_TEST_REAL, tau)
                seed_result["diagnostics"][method] = {
                    model: {"selection_R2": residualizers[model].selection_r2,
                            "selection_scale_summary": residualizers[model].selection_scale_summary}
                    for model in bank}
                np.savez(score_path(target, seed, method), y=y, test=test, cal=cal,
                         threshold=tau, models=np.array(bank))
            fold["seeds"][str(seed)] = seed_result
            print(f"seed={seed} target={target} " + "; ".join(
                f"{method}={seed_result['metrics'][method]['AUROC']:.4f}" for method in METHODS), flush=True)
        with open(os.path.join(OUT, "dart_cycle_mean_variance_p1_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired_vs_M1"] = paired_tests()
    results["decision"] = decisions(results, results["paired_vs_M1"])
    results["replication_max_score_error_M1_vs_P0"] = replication_check()
    with open(os.path.join(OUT, "dart_cycle_mean_variance_p1.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)
    print("replication error", results["replication_max_score_error_M1_vs_P0"], flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
