"""P0：L/Q/LQ/LQc 条件关系消融与同尺度 R/Rhat/residual 分解。"""

import json
import os
import sys

import numpy as np
from scipy.stats import t as student_t

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)
os.environ.setdefault("DART_N_REAL", "1000")
os.environ.setdefault("DART_REF_REAL", "300")
os.environ.setdefault("DART_SELECT_REAL", "200")
os.environ.setdefault("DART_CAL_REAL", "200")

from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_source_control_p0 as source  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast as paired_boot_macro  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_condition_p0")
SEEDS = tuple(int(x) for x in os.environ.get("DART_CYCLE_P0_SEEDS", ",".join(map(str, range(9)))).split(","))
CONDITIONS = ("raw_r", "residual_l", "residual_q", "residual_lq", "residual_lqc",
              "residual_shuffled_lq")
CONDITION_TO_MODEL = {
    "raw_r": "raw_r", "residual_l": "l", "residual_q": "q",
    "residual_lq": "lq", "residual_lqc": "lqc", "residual_shuffled_lq": "lqc",
}
COMPONENTS = ("reconstruction", "conditional_prediction", "cycle_residual")
BOOTSTRAPS = int(os.environ.get("DART_CYCLE_P0_BOOTSTRAPS", "2000"))


def primary_component(condition):
    return "reconstruction" if condition == "raw_r" else "cycle_residual"


def score_path(target, seed, condition, component=None):
    component = component or primary_component(condition)
    return os.path.join(OUT, f"scores_{target}_{condition}_{component}_seed{seed}.npz")


def component_scores(residualizer, images, indices, component):
    return np.asarray([residualizer.components(images[i], component) for i in indices])


def evaluate_components(residualizers, bank, data, cal_idx, test_idx, fake_test):
    output = {}
    for condition, residualizer in residualizers.items():
        for component in COMPONENTS:
            real_cal, real_test, fake_scores = [], [], []
            for model in bank:
                model_residualizer = residualizer[model]
                real_images = data[model]["real", "arf"]
                fake_images = data[model]["target", "arf"]
                real_cal.append(component_scores(model_residualizer, real_images, cal_idx, component))
                real_test.append(component_scores(model_residualizer, real_images, test_idx, component))
                fake_scores.append(component_scores(model_residualizer, fake_images, fake_test, component))
            cal = np.max(np.stack(real_cal, axis=1), axis=1)
            test = np.concatenate([np.max(np.stack(real_test, axis=1), axis=1),
                                   np.max(np.stack(fake_scores, axis=1), axis=1)])
            tau = conformal_tau(cal)
            y = np.array([0] * external.N_TEST_REAL + [1] * external.N_TEST_FAKE)
            metrics = source.family.c2i.metric(y, test, external.N_TEST_REAL, tau)
            output[condition, component] = (metrics, test, cal, tau, y)
    return output


def summarize(results):
    summary = {}
    for condition in CONDITIONS:
        per_seed, fprs, upper = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        for seed in SEEDS:
            entries = [results["folds"][target]["seeds"][str(seed)][condition][primary_component(condition)]
                       for target in external.TARGETS]
            per_seed.append(float(np.mean([entry["AUROC"] for entry in entries])))
            fprs.extend(entry["FPR"] for entry in entries)
            upper.extend(entry["FPR_CI95"][1] for entry in entries)
            for level in tprs:
                tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
        summary[condition] = {
            "macro_AUROC_per_seed": per_seed, "mean": float(np.mean(per_seed)),
            "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
            "FPR_mean": float(np.mean(fprs)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_Wilson_upper": max(upper),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    summary["selection_R2"] = {}
    for condition in CONDITIONS[1:]:
        values = [diagnostics["selection_R2"]
                  for fold in results["folds"].values() for seed_result in fold["seeds"].values()
                  for model, diagnostics in seed_result["diagnostics"][condition].items()]
        summary["selection_R2"][condition] = {
            "mean": float(np.mean(values)), "std": float(np.std(values)),
            "range": [min(values), max(values)],
        }
    return summary


def paired_tests():
    output = {}
    for baseline in ("raw_r", "residual_l", "residual_q", "residual_lq", "residual_shuffled_lq"):
        per_seed = {}
        for seed in SEEDS:
            paired = {}
            for target in external.TARGETS:
                candidate = np.load(score_path(target, seed, "residual_lqc"))
                reference = np.load(score_path(target, seed, baseline))
                paired[target] = (candidate["y"], candidate["test"], reference["test"])
            delta, interval = paired_boot_macro(paired, n_boot=BOOTSTRAPS, seed=36000 + seed)
            per_seed[str(seed)] = {"LQc_minus_baseline_bootstrap": delta, "CI95": interval}
        output[f"LQc_vs_{baseline}"] = per_seed
    return output


def mean_ci(values):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return [float(values[0]), float(values[0])]
    standard_error = values.std(ddof=1) / np.sqrt(len(values))
    radius = student_t.ppf(0.975, len(values) - 1) * standard_error
    return [float(values.mean() - radius), float(values.mean() + radius)]


def decisions(results, paired):
    summary = results["summary"]
    decisions = {}
    for baseline in ("raw_r", "residual_lq"):
        comparison = paired[f"LQc_vs_{baseline}"]
        empirical_deltas = [a - b for a, b in zip(
            summary["residual_lqc"]["macro_AUROC_per_seed"],
            summary[baseline]["macro_AUROC_per_seed"])]
        positive_ci = [comparison[str(seed)]["CI95"][0] > 0 for seed in SEEDS]
        decisions[f"LQc_vs_{baseline}"] = {
            "mean_paired_delta": float(np.mean(empirical_deltas)),
            "paired_seed_delta_CI95": mean_ci(empirical_deltas),
            "positive_paired_bootstrap_CI_seeds": int(sum(positive_ci)),
            "n_seeds": len(SEEDS),
            "criteria": {
                "mean_delta>0": bool(np.mean(empirical_deltas) > 0),
                "at_least_8_of_9_paired_CI_positive": bool(sum(positive_ci) >= min(8, len(SEEDS))),
                "TPR@5_noninferior_by_0.005": bool(
                    summary["residual_lqc"]["TPR@5%FPR"] >= summary[baseline]["TPR@5%FPR"] - 0.005),
                "max_FPR<=10%": bool(summary["residual_lqc"]["FPR_range"][1] <= 0.10),
            },
        }
        decisions[f"LQc_vs_{baseline}"]["supported"] = bool(all(
            decisions[f"LQc_vs_{baseline}"]["criteria"].values()))
    subset_pointwise_win = all(summary["residual_lqc"]["mean"] > summary[condition]["mean"]
                               for condition in ("residual_l", "residual_q", "residual_lq"))
    return {
        "primary_comparisons": decisions,
        "LQc_exceeds_every_proper_subset_pointwise": bool(subset_pointwise_win),
        "joint_conditioning_supported": bool(decisions["LQc_vs_residual_lq"]["supported"]
                                               and subset_pointwise_win),
        "residual_signal_supported": bool(decisions["LQc_vs_raw_r"]["supported"]),
        "preregistration": "primary=LQc vs LQ and Raw R; >0 mean delta; >=8/9 paired CI positive; "
                           "TPR@5 noninferior .005; max FPR<=.10; secondary L/Q/shuffle",
    }


def replication_check():
    if not os.path.exists(os.path.join(PROJ, "outputs", "dart_cycle_validation", "dart_cycle_validation.json")):
        return None
    from analysis import dart_cycle_validation as previous
    errors = []
    for target in external.TARGETS:
        for seed in SEEDS:
            current = np.load(score_path(target, seed, "residual_lqc"))["test"]
            saved = np.load(previous.score_path("current", target, "arf", seed, "max"))["test"]
            errors.append(float(np.max(np.abs(current - saved))))
    return max(errors)


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    arf = source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
    darg = source.torch_load(os.path.join(source.family.OUT, "packed_cycle.pt"))
    results = {"config": {
        "seeds": SEEDS, "conditions": CONDITIONS, "components": COMPONENTS,
        "targets": external.TARGETS, "models": external.MODELS, "aggregation": "max",
        "ridge": 1.0, "paired_bootstraps": BOOTSTRAPS,
        "protocol": "same ARF reference/selection/calibration/test and target fake; fixed test images; real-only fits",
        "shuffle": "joint L,Q rows permuted within scale on reference only; c unchanged; selection remains real",
        "component_scaling": "R, Rhat and residual within each condition use that condition's real-selection residual MAD",
        "example": True, "example_scope": "ARForensics 1000 real / 250 fake per target; not 84k full evaluation",
    }, "folds": {target: {"seeds": {}} for target in external.TARGETS}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx, _, _, fake_test = external.fixed_splits(seed)
        for target in external.TARGETS:
            bank = external.available_models(target)
            data = {model: source.normalize_model(arf, darg, model, ("arf",), ref_idx, {}, target)
                    for model in bank}
            residualizers = {condition: {} for condition in CONDITIONS}
            seed_result = {"diagnostics": {}}
            for condition in CONDITIONS:
                for model_index, model in enumerate(bank):
                    reference = [data[model]["real", "arf"][i] for i in ref_idx]
                    selection = [data[model]["real", "arf"][i] for i in select_idx]
                    residualizers[condition][model] = ConditionalResidualizer(
                        CONDITION_TO_MODEL[condition], shuffle=condition == "residual_shuffled_lq",
                        shuffle_seed=40000 + seed * 100 + model_index).fit(reference, selection)
                seed_result["diagnostics"][condition] = {
                    model: {"selection_R2": residualizers[condition][model].selection_r2,
                            "selection_residual_MAD": residualizers[condition][model].residual_scale}
                    for model in bank}
            evaluated = evaluate_components(residualizers, bank, data, cal_idx, test_idx, fake_test)
            for (condition, component), (metrics, test, cal, tau, y) in evaluated.items():
                seed_result.setdefault(condition, {})[component] = metrics
                np.savez(score_path(target, seed, condition, component), y=y, test=test, cal=cal,
                         threshold=tau, models=np.array(bank))
            results["folds"][target]["seeds"][str(seed)] = seed_result
            print(f"seed={seed} target={target} " + "; ".join(
                f"{condition}={seed_result[condition][primary_component(condition)]['AUROC']:.4f}"
                for condition in CONDITIONS), flush=True)
        with open(os.path.join(OUT, "dart_cycle_condition_p0_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired_LQc"] = paired_tests()
    results["decision"] = decisions(results, results["paired_LQc"])
    results["replication_max_score_error_vs_cycle_validation"] = replication_check()
    with open(os.path.join(OUT, "dart_cycle_condition_p0.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)
    print("replication error", results["replication_max_score_error_vs_cycle_validation"], flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
