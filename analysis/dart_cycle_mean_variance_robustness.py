"""P1 补充：均值—方差模型的跨 codec 与 ImageNet-V2 独立校准验证。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_mean_variance_p1 as p1  # noqa: E402
from analysis import dart_cycle_robustness as base  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_mean_variance import MeanVarianceResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_mean_variance_robustness")
SEEDS = base.SEEDS


def score_path(codec, seed, method, generator):
    return os.path.join(OUT, f"scores_{codec}_{method}_seed{seed}_{generator}.npz")


def external_path(seed, method):
    return os.path.join(OUT, f"external_{method}_seed{seed}.npz")


def bank_score(residualizers, images, models=base.c2i.MODELS):
    scores = []
    for model in models:
        scores.append([residualizers[model].image_score(image) for image in images[model]])
    return np.max(np.stack(scores, axis=1), axis=1)


def summarize(results):
    summary = {"codecs": {}, "external": {}}
    for codec in base.CODECS:
        codec_summary = {}
        for method in p1.METHODS:
            entries = [results["seeds"][str(seed)]["codecs"][codec][method] for seed in SEEDS]
            per_generator = [x["per_generator"] for x in entries]
            tpr01 = [g[generator]["TPR@0.1%FPR"] for g in per_generator for generator in base.c2i.FAKE_GENS]
            tpr1 = [g[generator]["TPR@1%FPR"] for g in per_generator for generator in base.c2i.FAKE_GENS]
            tpr5 = [g[generator]["TPR@5%FPR"] for g in per_generator for generator in base.c2i.FAKE_GENS]
            codec_summary[method] = {
                "macro_AUROC_per_seed": [x["macro_AUROC"] for x in entries],
                "mean": float(np.mean([x["macro_AUROC"] for x in entries])),
                "std": float(np.std([x["macro_AUROC"] for x in entries], ddof=1)),
                "FPR_range": [min(x["FPR"] for x in entries), max(x["FPR"] for x in entries)],
                "TPR@0.1%FPR": float(np.mean(tpr01)), "TPR@1%FPR": float(np.mean(tpr1)),
                "TPR@5%FPR": float(np.mean(tpr5)),
            }
        summary["codecs"][codec] = codec_summary
    for method in p1.METHODS:
        entries = [results["seeds"][str(seed)]["external"][method] for seed in SEEDS]
        summary["external"][method] = {
            "original_threshold_FPR": [x["original_FPR_all300"] for x in entries],
            "recalibrated_FPR": [x["recalibrated_FPR_test150"] for x in entries],
            "recalibrated_FPR_one_sided_95_upper": [x["recalibrated_FPR_one_sided_95_upper"] for x in entries],
            "external_macro_AUROC": float(np.mean([x["recalibrated_macro_AUROC"] for x in entries])),
        }
    return summary


def paired_tests():
    output = {}
    for codec in base.CODECS:
        for method in p1.METHODS[1:]:
            rows = {}
            for seed in SEEDS:
                paired = {}
                for generator in base.c2i.FAKE_GENS:
                    candidate = np.load(score_path(codec, seed, method, generator))
                    baseline = np.load(score_path(codec, seed, "M1_ridge_global_mad", generator))
                    paired[generator] = (candidate["y"], candidate["test"], baseline["test"])
                delta, interval = paired_boot_macro_fast(paired, n_boot=1000, seed=61000 + seed)
                rows[str(seed)] = {"candidate_minus_M1_bootstrap": delta, "CI95": interval}
            output[f"{codec}::{method}"] = rows
    return output


def decision(results):
    m1 = results["summary"]["codecs"]
    deltas = {codec: results["summary"]["codecs"][codec]["M3_ridge_conditional_variance"]["mean"]
              - m1[codec]["M1_ridge_global_mad"]["mean"] for codec in base.CODECS}
    external_delta = (results["summary"]["external"]["M3_ridge_conditional_variance"]["external_macro_AUROC"]
                      - results["summary"]["external"]["M1_ridge_global_mad"]["external_macro_AUROC"])
    max_external_fpr = max(results["summary"]["external"]["M3_ridge_conditional_variance"]["recalibrated_FPR"])
    criteria = {
        "M3_mean_delta_positive_at_every_codec": bool(all(x > 0 for x in deltas.values())),
        "M3_external_AUROC_noninferior_by_0.005": bool(external_delta >= -0.005),
        "M3_external_recalibrated_FPR<=10%": bool(max_external_fpr <= 0.10),
    }
    return {"M3_minus_M1_by_codec": deltas, "M3_minus_M1_external_AUROC": external_delta,
            "criteria": criteria, "robust_M3_supported": bool(all(criteria.values()))}


def replication_check():
    errors = []
    for seed in SEEDS:
        for generator in base.c2i.FAKE_GENS:
            current = np.load(score_path("original", seed, "M1_ridge_global_mad", generator))["test"]
            saved = np.load(os.path.join(
                base.OUT, f"scores_original_max_cycle_residual_seed{seed}_{generator}.npz"))["test"]
            errors.append(float(np.max(np.abs(current - saved))))
    return max(errors)


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    original = {(ds, model): base.c2i.pack(ds, model)
                for ds in base.c2i.DATASETS for model in base.c2i.MODELS}
    compressed = {}
    for codec in base.CODECS[1:]:
        root = os.path.join(base.c2i.OUT, f"codec_{codec}")
        compressed[codec] = {(ds, model): base.pack_cached(os.path.join(
            root, f"dataset={ds}_model={model}.pt"))
            for ds in base.c2i.DATASETS for model in base.c2i.MODELS}
    external_real = {model: base.pack_cached(base.imagenet.cache_path(model, shard=False))
                     for model in base.c2i.MODELS}
    results = {"config": {
        "seeds": SEEDS, "codecs": base.CODECS, "methods": p1.METHOD_SPECS,
        "aggregation": "max", "external_real": "ImageNet-V2 300; disjoint 150 calibration / 150 test",
        "protocol": "original real reference/selection; frozen features; no fake-label fitting",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx, _, _, fake_test = base.c2i.fixed_test_split(seed)
        seed_result = {"codecs": {}, "external": {}}
        for method, (mean_model, scale_model) in p1.METHOD_SPECS.items():
            residualizers = {}
            for model in base.c2i.MODELS:
                residualizers[model] = MeanVarianceResidualizer(
                    mean_model, scale_model, seed=seed).fit(
                        [original["real", model][i] for i in ref_idx],
                        [original["real", model][i] for i in select_idx])
            cal = bank_score(residualizers, {
                model: base.take(original["real", model], cal_idx) for model in base.c2i.MODELS})
            tau = conformal_tau(cal)
            external = bank_score(residualizers, external_real)
            perm = np.random.RandomState(5000).permutation(len(external))
            ext_cal_idx, ext_test_idx = perm[:150], perm[150:]
            ext_tau = conformal_tau(external[ext_cal_idx])
            original_fp = int((external > tau).sum())
            recal_fp = int((external[ext_test_idx] > ext_tau).sum())
            external_result = {
                "original_FPR_all300": original_fp / 300,
                "original_FPR_CI95": wilson_interval(original_fp, 300),
                "recalibrated_FPR_test150": recal_fp / 150,
                "recalibrated_FPR_CI95": wilson_interval(recal_fp, 150),
                "recalibrated_FPR_one_sided_95_upper": wilson_interval(
                    recal_fp, 150, z=1.6448536269514722)[1],
                "per_generator": {},
            }
            np.savez(external_path(seed, method), external=external, cal=cal, threshold=tau,
                     ext_cal_idx=ext_cal_idx, ext_test_idx=ext_test_idx, external_threshold=ext_tau)
            for codec in base.CODECS:
                packed = original if codec == "original" else compressed[codec]
                real = bank_score(residualizers, {
                    model: packed["real", model] if codec != "original"
                    else base.take(packed["real", model], test_idx) for model in base.c2i.MODELS})
                per_generator = {}
                for generator in base.c2i.FAKE_GENS:
                    fake = bank_score(residualizers, {
                        model: packed[generator, model] if codec != "original"
                        else base.take(packed[generator, model], fake_test) for model in base.c2i.MODELS})
                    y = np.array([0] * len(real) + [1] * len(fake))
                    test = np.concatenate([real, fake])
                    per_generator[generator] = base.c2i.metric(y, test, len(real), tau)
                    np.savez(score_path(codec, seed, method, generator), y=y, test=test,
                             cal=cal, threshold=tau)
                    if codec == "original":
                        ext_fake = fake
                        ext_y = np.array([0] * len(ext_test_idx) + [1] * len(ext_fake))
                        ext_test = np.concatenate([external[ext_test_idx], ext_fake])
                        external_result["per_generator"][generator] = base.c2i.metric(
                            ext_y, ext_test, len(ext_test_idx), ext_tau)
                seed_result["codecs"].setdefault(codec, {})[method] = {
                    "per_generator": per_generator,
                    "macro_AUROC": float(np.mean([x["AUROC"] for x in per_generator.values()])),
                    "FPR": float(per_generator["var_d16"]["FPR"]),
                }
            external_result["recalibrated_macro_AUROC"] = float(np.mean([
                x["AUROC"] for x in external_result["per_generator"].values()]))
            seed_result["external"][method] = external_result
            print(f"seed={seed} method={method} complete", flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "dart_cycle_mean_variance_robustness_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired_vs_M1"] = paired_tests()
    results["decision"] = decision(results)
    results["replication_max_score_error_M1_original"] = replication_check()
    with open(os.path.join(OUT, "dart_cycle_mean_variance_robustness.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
