"""P1 补充：条件均值—方差模型的跨真实来源与 DARG 反向评估。"""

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

from analysis import dart_cycle_mean_variance_p1 as p1  # noqa: E402
from analysis import dart_cycle_validation as validation  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_source_control_p0 as source  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_mean_variance import MeanVarianceResidualizer  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_mean_variance_transfer")
SEEDS = tuple(int(x) for x in os.environ.get("DART_CYCLE_TRANSFER_SEEDS", "0,1,2").split(","))
CONDITIONS = ("current", "darg_transfer", "balanced")


def score_path(condition, target, eval_source, seed, method):
    return os.path.join(OUT, f"scores_{condition}_{target}_{eval_source}_{method}_seed{seed}.npz")


def evaluate_scores(residualizers, bank, data, eval_source, cal_idx, test_idx, fake_test):
    cal_bank, real_bank, fake_bank = [], [], []
    for model in bank:
        residualizer = residualizers[model]
        real_images = data[model]["real", eval_source]
        fake_images = data[model]["target", eval_source]
        cal_bank.append(p1.image_scores(residualizer, real_images, cal_idx))
        real_bank.append(p1.image_scores(residualizer, real_images, test_idx))
        fake_bank.append(p1.image_scores(residualizer, fake_images, fake_test))
    cal = np.max(np.stack(cal_bank, axis=1), axis=1)
    test = np.concatenate([np.max(np.stack(real_bank, axis=1), axis=1),
                           np.max(np.stack(fake_bank, axis=1), axis=1)])
    tau = conformal_tau(cal)
    y = np.array([0] * external.N_TEST_REAL + [1] * external.N_TEST_FAKE)
    return source.family.c2i.metric(y, test, external.N_TEST_REAL, tau), test, cal, tau, y


def summarize(results):
    summary = {}
    for condition in CONDITIONS:
        summary[condition] = {}
        source_targets = {}
        for target in external.TARGETS:
            for eval_source in validation.eval_sources(condition, target):
                source_targets.setdefault(eval_source, []).append(target)
        for eval_source, targets in source_targets.items():
            source_summary = {}
            for method in p1.METHODS:
                per_seed, fprs, tpr1, tpr5 = [], [], [], []
                for seed in SEEDS:
                    entries = [results["folds"][f"{condition}::{target}::{eval_source}"]["seeds"][str(seed)][method]
                               for target in targets]
                    per_seed.append(float(np.mean([x["AUROC"] for x in entries])))
                    fprs.extend(x["FPR"] for x in entries)
                    tpr1.extend(x["TPR@1%FPR"] for x in entries)
                    tpr5.extend(x["TPR@5%FPR"] for x in entries)
                source_summary[method] = {
                    "macro_AUROC_per_seed": per_seed, "mean": float(np.mean(per_seed)),
                    "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else 0.0,
                    "FPR_range": [min(fprs), max(fprs)],
                    "TPR@1%FPR": float(np.mean(tpr1)), "TPR@5%FPR": float(np.mean(tpr5)),
                }
            summary[condition][eval_source] = source_summary
    return summary


def paired_tests():
    output = {}
    for condition in CONDITIONS:
        for eval_source in ("arf", "darg"):
            targets = [target for target in external.TARGETS
                       if eval_source in validation.eval_sources(condition, target)]
            if not targets:
                continue
            for method in p1.METHODS[1:]:
                rows = {}
                for seed in SEEDS:
                    paired = {}
                    for target in targets:
                        candidate = np.load(score_path(condition, target, eval_source, seed, method))
                        baseline = np.load(score_path(
                            condition, target, eval_source, seed, "M1_ridge_global_mad"))
                        paired[target] = (candidate["y"], candidate["test"], baseline["test"])
                    delta, interval = paired_boot_macro_fast(paired, n_boot=1000, seed=56000 + seed)
                    rows[str(seed)] = {"candidate_minus_M1_bootstrap": delta, "CI95": interval}
                output[f"{condition}::{eval_source}::{method}"] = rows
    return output


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    arf = source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
    darg = source.torch_load(os.path.join(source.family.OUT, "packed_cycle.pt"))
    results = {"config": {
        "seeds": SEEDS, "conditions": CONDITIONS, "methods": p1.METHOD_SPECS,
        "aggregation": "max", "protocol": "same fixed tests; real-only mean/variance fits; independent calibration",
        "example": True, "note": "3-seed transfer sensitivity analysis; not independent dataset replication",
    }, "folds": {}}
    for condition in CONDITIONS:
        sources = source.real_sources(condition)
        for target in external.TARGETS:
            bank = external.available_models(target)
            for seed in SEEDS:
                ref_idx, select_idx, cal_idx, test_idx, _, _, fake_test = external.fixed_splits(seed)
                data = {model: source.normalize_model(arf, darg, model, sources, ref_idx, {}, target)
                        for model in bank}
                for eval_source in validation.eval_sources(condition, target):
                    fold_name = f"{condition}::{target}::{eval_source}"
                    seed_result = {}
                    for method, (mean_model, scale_model) in p1.METHOD_SPECS.items():
                        residualizers = {}
                        for model in bank:
                            reference = [data[model]["real", src][i] for src in sources for i in ref_idx]
                            selection = [data[model]["real", src][i] for src in sources for i in select_idx]
                            residualizers[model] = MeanVarianceResidualizer(
                                mean_model, scale_model, seed=seed).fit(reference, selection)
                        metrics, test, cal, tau, y = evaluate_scores(
                            residualizers, bank, data, eval_source, cal_idx, test_idx, fake_test)
                        seed_result[method] = metrics
                        np.savez(score_path(condition, target, eval_source, seed, method),
                                 y=y, test=test, cal=cal, threshold=tau, models=np.array(bank))
                    results["folds"].setdefault(fold_name, {"bank": bank, "seeds": {}})["seeds"][str(seed)] = seed_result
                    print(f"{condition} target={target} source={eval_source} seed={seed} " + "; ".join(
                        f"{method}={seed_result[method]['AUROC']:.4f}" for method in p1.METHODS), flush=True)
        with open(os.path.join(OUT, "dart_cycle_mean_variance_transfer_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired_vs_M1"] = paired_tests()
    with open(os.path.join(OUT, "dart_cycle_mean_variance_transfer.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
