"""QS-ACDD 的 EncLoss、尺度分布与受约束注意力改进验证。"""

import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_external_families as experiment  # noqa: E402
from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import dataprov_unknown_families as dp  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_provenance_improvements")
SEEDS = experiment.SEEDS
TARGETS = experiment.TARGETS
VARIANTS = {
    "qs_base": (False, False, False),
    "qs_enc": (True, False, False),
    "qs_enc_dist": (True, True, False),
    "qs_enc_dist_attention": (True, True, True),
}
METHODS = ("semantic",) + tuple(VARIANTS)


def score_path(target, method, seed):
    return os.path.join(OUT, f"scores_{target}_{method}_seed{seed}.npz")


def feature_path(seed):
    return os.path.join(OUT, f"features_seed{seed}.npz")


def model_features(residualizer, image, use_dist):
    x, rec, _ = residualizer.design([image])
    quant = image[:, 18]
    residual = rec - x @ residualizer.coef
    scale = residualizer.residual_scale
    base = [rec.mean() / scale, quant.mean() / scale, residual.mean() / scale]
    if not use_dist:
        return np.asarray(base, dtype=np.float32)
    output = list(base)
    for values in (rec, quant, residual):
        output.extend(np.quantile(values, [0.1, 0.5, 0.9]) / scale)
    return np.asarray(output, dtype=np.float32)


def build_features(seed, real_packed, fake_packed, darg_packed):
    ref_idx, select_idx, _, _, _, _, _ = experiment.conditions.c2i.fixed_test_split(seed)
    caches = {family: np.load(dp.cache_path(family)) for family in dp.FAMILIES}
    arrays = {}
    for model in experiment.conditions.c2i.MODELS:
        residualizer = ConditionalResidualizer("q").fit(
            [real_packed[model][i] for i in ref_idx],
            [real_packed[model][i] for i in select_idx])
        family = dp.MODEL_FAMILY[model]
        datasets = {"ImageNet_real": real_packed[model]}
        datasets.update({target: fake_packed[target][model] for target in TARGETS})
        datasets.update({name: images[model] for name, images in darg_packed.items()})
        for use_dist in (False, True):
            for name, images in datasets.items():
                base = np.stack([model_features(residualizer, image, use_dist) for image in images])
                enc = caches[family][f"enc_loss::{name}"][:, None]
                values = np.concatenate([base, enc], axis=1)
                if name == "ImageNet_real":
                    center = values[ref_idx].mean(axis=0)
                    scale = values[ref_idx].std(axis=0) + 1e-6
                arrays[f"{use_dist}::{model}::{name}"] = (values - center) / scale
    np.savez(feature_path(seed), **arrays)
    return arrays


def stack(arrays, name, indices, bank, use_dist, use_enc=True):
    values = [arrays[f"{use_dist}::{model}::{name}"][indices] for model in bank]
    if not use_enc:
        values = [value[..., :-1] for value in values]
    return np.stack(values, axis=1)


def summarize(results):
    summary = {}
    for method in METHODS:
        macro, fprs, uppers = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        per_target = {target: [] for target in TARGETS}
        for seed in SEEDS:
            entries = [results["seeds"][str(seed)][target][method] for target in TARGETS]
            macro.append(float(np.mean([entry["AUROC"] for entry in entries])))
            for target, entry in zip(TARGETS, entries):
                per_target[target].append(entry["AUROC"])
            fprs.extend(entry["FPR"] for entry in entries)
            uppers.extend(entry["FPR_one_sided_95_upper"] for entry in entries)
            for level in tprs:
                tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
        summary[method] = {
            "macro_AUROC_per_seed": macro, "mean": float(np.mean(macro)),
            "std": float(np.std(macro, ddof=1)),
            "per_target_mean_AUROC": {target: float(np.mean(values))
                                      for target, values in per_target.items()},
            "FPR_range": [min(fprs), max(fprs)], "worst_FPR_one_sided_95_upper": max(uppers),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    return summary


def paired_tests():
    output = {}
    for method in VARIANTS:
        if method == "qs_base":
            continue
        rows = {}
        for seed in SEEDS:
            paired = {}
            for target in TARGETS:
                candidate = np.load(score_path(target, method, seed))
                baseline = np.load(score_path(target, "qs_base", seed))
                paired[target] = (candidate["y"], candidate["test"], baseline["test"])
            delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=121000 + seed)
            rows[str(seed)] = {"candidate_minus_qs_base_bootstrap": delta, "CI95": interval}
        output[f"{method}_vs_qs_base"] = rows
    return output


def decisions(results, paired):
    summary = results["summary"]
    output = {}
    for method in VARIANTS:
        if method == "qs_base":
            continue
        deltas = [a - b for a, b in zip(summary[method]["macro_AUROC_per_seed"],
                                        summary["qs_base"]["macro_AUROC_per_seed"])]
        positive = [paired[f"{method}_vs_qs_base"][str(seed)]["CI95"][0] > 0 for seed in SEEDS]
        criteria = {
            "mean_delta>=0.005": bool(np.mean(deltas) >= 0.005),
            "at_least_4_of_5_paired_CI_positive": bool(sum(positive) >= 4),
            "TPR@5_noninferior_by_0.005": bool(summary[method]["TPR@5%FPR"] >=
                                               summary["qs_base"]["TPR@5%FPR"] - 0.005),
            "max_FPR<=10%": bool(summary[method]["FPR_range"][1] <= 0.10),
        }
        output[method] = {"mean_delta": float(np.mean(deltas)),
                          "positive_CI_seeds": int(sum(positive)),
                          "criteria": criteria, "GO": bool(all(criteria.values()))}
    return output


def evaluate():
    clip = np.load(experiment.FEATURES)
    real_packed = {model: experiment.base.pack("ImageNet_real", model)
                   for model in experiment.conditions.c2i.MODELS}
    fake_packed = {target: {model: experiment.base.pack(target, model)
                            for model in experiment.conditions.c2i.MODELS} for target in TARGETS}
    generators = tuple(dict.fromkeys(gen for gens in experiment.TRAIN_BY_TARGET.values() for gen in gens))
    darg_packed = {gen: {model: experiment.protocol.c2i.pack(gen, model)
                         for model in experiment.conditions.c2i.MODELS} for gen in generators}
    results = {"config": {
        "seeds": SEEDS, "targets": TARGETS, "variants": VARIANTS,
        "protocol": "same unknown-family training and test as QS-ACDD; quantile shrinkage retained",
        "features": "R/Q/Residual-Q + EncLoss + per-scale q10/q50/q90 + masked learned attention",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, _, _, _, _, _ = experiment.conditions.c2i.fixed_test_split(seed)
        train_idx, val_idx, _ = experiment.conditions.c2i.fake_split(seed)
        features = dict(np.load(feature_path(seed))) if os.path.exists(feature_path(seed)) \
            else build_features(seed, real_packed, fake_packed, darg_packed)
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        cal_idx, test_idx = permutation[:500], permutation[500:]
        seed_result = {}
        for target in TARGETS:
            bank = experiment.base.BANKS[target]
            train_gens = experiment.TRAIN_BY_TARGET[target]
            semantic_train_x = [clip["ImageNet_real"][ref_idx]]
            semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
            prov_train = {False: [stack(features, "ImageNet_real", ref_idx, bank, False)],
                          True: [stack(features, "ImageNet_real", ref_idx, bank, True)]}
            semantic_val_x = [clip["ImageNet_real"][select_idx]]
            semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
            prov_val = {False: [stack(features, "ImageNet_real", select_idx, bank, False)],
                        True: [stack(features, "ImageNet_real", select_idx, bank, True)]}
            for generator in train_gens:
                semantic_train_x.append(clip[generator][train_idx])
                semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
                semantic_val_x.append(clip[generator][val_idx])
                semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
                for use_dist in (False, True):
                    prov_train[use_dist].append(stack(features, generator, train_idx, bank, use_dist))
                    prov_val[use_dist].append(stack(features, generator, val_idx, bank, use_dist))
            semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
            semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
            semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
            semantic_val_y = np.concatenate(semantic_val_y)
            prov_train = {key: torch.tensor(np.concatenate(value), dtype=torch.float32)
                          for key, value in prov_train.items()}
            prov_val = {key: torch.tensor(np.concatenate(value), dtype=torch.float32)
                        for key, value in prov_val.items()}
            torch.manual_seed(seed)
            semantic_head, baseline_val_ap = univfd.train_linear(
                semantic_train_x.numpy(), semantic_train_y.numpy(),
                (semantic_val_x.numpy(), semantic_val_y), seed)
            target_result = {"baseline_val_AP": baseline_val_ap, "variants": {}}
            real_tensor = torch.tensor(clip["ImageNet_real"], dtype=torch.float32)
            fake_tensor = torch.tensor(clip[target], dtype=torch.float32)
            for method, (use_enc, use_dist, attention) in VARIANTS.items():
                if not use_enc:
                    provenance_train = prov_train[False][..., :-1]
                    provenance_val = prov_val[False][..., :-1]
                else:
                    provenance_train = prov_train[use_dist]
                    provenance_val = prov_val[use_dist]
                dimension = 3 + int(use_enc) + 9 * int(use_dist)
                adapter, info = acdd.train_adapter(
                    semantic_head, semantic_train_x, provenance_train, semantic_train_y,
                    semantic_val_x, provenance_val, semantic_val_y,
                    seed + (100 if attention else 0), True, provenance_dim=dimension,
                    attention=attention)
                real_prov = stack(features, "ImageNet_real", np.arange(1000), bank, use_dist, use_enc)
                fake_prov = stack(features, target, np.arange(300), bank, use_dist, use_enc)
                anchor_scale = acdd.validation_logit(
                    semantic_head, None, semantic_val_x[:experiment.conditions.c2i.N_SELECT_REAL],
                    provenance_val[:experiment.conditions.c2i.N_SELECT_REAL],
                    attention=attention).std().item()
                correction_scale, ratio, bound = acdd.quantile_calibration_scale(
                    semantic_head, adapter, real_tensor[cal_idx], real_prov[cal_idx],
                    anchor_scale=anchor_scale, attention=attention)
                real_all = acdd.validation_logit_scaled(
                    semantic_head, adapter, real_tensor, real_prov, correction_scale,
                    attention=attention).sigmoid().numpy()
                fake_all = acdd.validation_logit_scaled(
                    semantic_head, adapter, fake_tensor, fake_prov, correction_scale,
                    attention=attention).sigmoid().numpy()
                cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
                tau = conformal_tau(cal)
                y = np.array([0] * len(real) + [1] * len(fake))
                scores = np.concatenate([real, fake])
                target_result[method] = metric(y, scores, len(real), tau)
                fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                target_result[method].update({
                    "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                })
                np.savez(score_path(target, method, seed), y=y, test=scores, cal=cal,
                         threshold=tau, models=np.array(bank),
                         external_cal_idx=cal_idx, external_test_idx=test_idx)
                adapted_raw = acdd.validation_logit_scaled(
                    semantic_head, adapter, real_tensor, real_prov, correction_scale,
                    attention=attention)
                semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
                correction = (adapted_raw - semantic_raw)[test_idx]
                tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                target_result["variants"][method] = {
                    **info, "correction_scale": correction_scale,
                    "correction_ratio": ratio, "disagreement_bound": bound,
                    "real_test_correction_tail": tail,
                }
            real_all = acdd.validation_logit(semantic_head, None, real_tensor, real_prov).sigmoid().numpy()
            fake_all = acdd.validation_logit(semantic_head, None, fake_tensor, fake_prov).sigmoid().numpy()
            cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
            tau = conformal_tau(cal)
            y = np.array([0] * len(real) + [1] * len(fake))
            scores = np.concatenate([real, fake])
            target_result["semantic"] = metric(y, scores, len(real), tau)
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            target_result["semantic"].update({
                "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
            })
            np.savez(score_path(target, "semantic", seed), y=y, test=scores, cal=cal,
                     threshold=tau, models=np.array(bank),
                     external_cal_idx=cal_idx, external_test_idx=test_idx)
            seed_result[target] = target_result
            print(f"seed={seed} target={target} " + "; ".join(
                f"{method}={target_result[method]['AUROC']:.4f}" for method in METHODS), flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "qs_provenance_improvements_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decisions(results, results["paired"])
    with open(os.path.join(OUT, "qs_provenance_improvements.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    evaluate()


if __name__ == "__main__":
    main()
