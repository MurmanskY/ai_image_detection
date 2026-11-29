"""RAR/LlamaGen/VAR 外部数据的系统 model-bank coverage 分析。"""

import itertools
import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_external_conditions as conditions  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "cycle_rar_bank_coverage")
SEEDS = conditions.SEEDS
METHOD_TO_CONDITION = {"raw_r": "raw_r", "residual_q": "q", "residual_lpq": "lq"}
METHODS = tuple(METHOD_TO_CONDITION)
MODELS = conditions.c2i.MODELS
FAMILY = {
    "var_d20": "VAR", "var_d30": "VAR", "llamagen_b256": "LlamaGen",
    "llamagen_l256": "LlamaGen", "rar_l": "RAR",
}
TARGET_FAMILY = {"LlamaGen_fake": "LlamaGen", "RAR_fake": "RAR", "VAR_fake": "VAR"}


def bank_name(bank):
    return "+".join(bank)


def all_banks():
    return tuple(subset for size in range(1, len(MODELS) + 1)
                 for subset in itertools.combinations(MODELS, size))


def cache_path(seed):
    return os.path.join(OUT, f"model_scores_seed{seed}.npz")


def build_cache(seed, original, packed, residualizers, cal_idx, test_idx):
    arrays = {}
    for method in METHODS:
        for model in MODELS:
            residualizer = residualizers[model][method]
            component = "reconstruction" if method == "raw_r" else "cycle_residual"
            for dataset in conditions.base.DATASETS:
                values = [residualizer.components(image, component) for image in packed[model][dataset]]
                arrays[f"{method}::{model}::{dataset}"] = np.asarray(values)
    arrays["cal_idx"], arrays["test_idx"] = cal_idx, test_idx
    np.savez(cache_path(seed), **arrays)


def evaluate_bank(cache, method, bank, target, cal_idx, test_idx):
    def aggregate(dataset, indices):
        values = np.stack([cache[f"{method}::{model}::{dataset}"][indices] for model in bank], axis=1)
        return np.max(values, axis=1)
    fake_idx = np.arange(300)
    cal = aggregate("ImageNet_real", cal_idx)
    real = aggregate("ImageNet_real", test_idx)
    fake = aggregate(target, fake_idx)
    tau = conformal_tau(cal)
    y = np.array([0] * 500 + [1] * 300)
    scores = np.concatenate([real, fake])
    result = metric(y, scores, 500, tau)
    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, 500, z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 300,
    })
    return result


def bank_role(bank, target):
    target_family = TARGET_FAMILY[target]
    families = {FAMILY[model] for model in bank}
    if len(families) == 1 and target_family not in families:
        return "leave_two_single_other_family"
    if target_family in families:
        return "target_family_available"
    return "target_family_excluded"


def summarize(results):
    summary = {}
    for target in conditions.base.TARGETS:
        target_summary = {}
        for method in METHODS:
            roles = {}
            additions = {}
            for bank in all_banks():
                role = bank_role(bank, target)
                values = [results["seeds"][str(seed)][target][method][bank_name(bank)]["AUROC"]
                          for seed in SEEDS]
                roles.setdefault(role, {})[bank_name(bank)] = {
                    "mean_AUROC": float(np.mean(values)),
                    "per_seed_AUROC": values,
                    "bank_size": len(bank),
                }
            for base_size in range(1, len(MODELS)):
                for base in itertools.combinations(MODELS, base_size):
                    base_name = bank_name(base)
                    for added in MODELS:
                        if added in base:
                            continue
                        expanded = tuple(model for model in MODELS if model in base + (added,))
                        deltas = [results["seeds"][str(seed)][target][method][bank_name(expanded)]["AUROC"]
                                  - results["seeds"][str(seed)][target][method][base_name]["AUROC"]
                                  for seed in SEEDS]
                        additions.setdefault(added, {}).setdefault(str(base_size), []).extend(deltas)
            target_summary[method] = {
                "roles": roles,
                "paired_addition": {
                    added: {str(size): {"n": len(values), "mean_delta_AUROC": float(np.mean(values)),
                                        "min_delta_AUROC": min(values), "max_delta_AUROC": max(values)}
                            for size, values in by_size.items()}
                    for added, by_size in additions.items()},
            }
        summary[target] = target_summary
    return summary


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    original = {model: conditions.pack_original(model) for model in MODELS}
    packed = {model: {dataset: conditions.pack_external(dataset, model)
                      for dataset in conditions.base.DATASETS} for model in MODELS}
    results = {"config": {
        "seeds": SEEDS, "methods": METHOD_TO_CONDITION, "models": MODELS, "family": FAMILY,
        "target_family": TARGET_FAMILY, "aggregation": "max", "external_calibration": 500,
        "protocol": "all nonempty bank subsets; fixed fake/test; leave-one and leave-two family analysis",
        "note": "pseudo-condition LpQ sensitivity; Q and Raw R do not need class conditions; descriptive coverage analysis, not test-selected banks",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, _, _, _, _, _ = conditions.c2i.fixed_test_split(seed)
        residualizers = {}
        for model in MODELS:
            reference = [original[model][i] for i in ref_idx]
            selection = [original[model][i] for i in select_idx]
            residualizers[model] = {method: ConditionalResidualizer(condition).fit(reference, selection)
                                    for method, condition in METHOD_TO_CONDITION.items()}
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        cal_idx, test_idx = permutation[:500], permutation[500:]
        if os.path.exists(cache_path(seed)):
            cache = dict(np.load(cache_path(seed)))
            assert np.array_equal(cache["cal_idx"], cal_idx) and np.array_equal(cache["test_idx"], test_idx)
        else:
            build_cache(seed, original, packed, residualizers, cal_idx, test_idx)
            cache = dict(np.load(cache_path(seed)))
        seed_result = {}
        for target in conditions.base.TARGETS:
            seed_result[target] = {}
            for method in METHODS:
                seed_result[target][method] = {}
                for bank in all_banks():
                    seed_result[target][method][bank_name(bank)] = evaluate_bank(
                        cache, method, bank, target, cal_idx, test_idx)
        results["seeds"][str(seed)] = seed_result
        print(f"coverage seed={seed} complete", flush=True)
        with open(os.path.join(OUT, "cycle_rar_bank_coverage_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "cycle_rar_bank_coverage.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
