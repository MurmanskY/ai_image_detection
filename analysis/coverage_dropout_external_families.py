"""ACDD 的独立 LlamaGen/RAR/VAR 三家族 Q/R 泛化验证。"""

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import dart_cycle_external_conditions as conditions  # noqa: E402
from analysis import dart_cycle_external_p3 as base  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "coverage_dropout_external_families")
FEATURES = os.path.join(OUT, "clip_features.npz")
SEEDS = conditions.SEEDS
TARGETS = base.TARGETS
METHODS = ("raw_r", "residual_q", "semantic", "fusion_plain", "fusion_coverage",
           "fusion_risk_constrained", "fusion_calibrated_gate", "fusion_quantile_gate")
TRAIN_BY_TARGET = {
    "LlamaGen_fake": ("var_d16", "rar_b", "hmar_d16"),
    "RAR_fake": ("var_d16", "hmar_d16", "llamagen_b256"),
    "VAR_fake": ("rar_b", "hmar_d16", "llamagen_b256"),
}
PROVENANCE_DIM = 3


def score_path(target, method, seed):
    return os.path.join(OUT, f"scores_{target}_{method}_seed{seed}.npz")


def provenance_path(seed):
    return os.path.join(OUT, f"provenance_seed{seed}.npz")


def training_paths():
    paths = univfd.training_paths()
    dataset = ImageFolder(os.path.join(protocol.c2i.DATA_ROOT, "llamagen_b256"))
    selected = protocol.c2i.selected_indices(len(dataset), "llamagen_b256")
    paths["llamagen_b256"] = [dataset.samples[i][0] for i in selected]
    manifest = base.load_manifest()
    for name in base.DATASETS:
        paths[name] = [os.path.join(PROJ, path) for path in manifest[name]]
    return paths


@torch.inference_mode()
def extract_features():
    os.makedirs(OUT, exist_ok=True)
    use_cpu = os.environ.get("DART_ACDD_DEVICE", "cuda") == "cpu"
    if use_cpu:
        device = torch.device("cpu")
    else:
        if "DART_ACDD_GPU" in os.environ:
            os.environ["DART_P3_GPU"] = os.environ["DART_ACDD_GPU"]
            base.acquire_gpu()
        else:
            protocol.c2i.acquire_gpu()
        device = torch.device("cuda:0")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    transform = T.Compose([
        T.Resize(224), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD),
    ])
    output = {}
    batch_size = int(os.environ.get("DART_ACDD_BATCH", "64"))
    for name, paths in training_paths().items():
        loader = DataLoader(univfd.Images(paths, transform), batch_size=batch_size,
                            num_workers=4, pin_memory=True)
        values = []
        for images in loader:
            values.append(backbone(images.to(device)).float().cpu().numpy())
        output[name] = np.concatenate(values)
        print(f"CLIP {name}: {output[name].shape}", flush=True)
    np.savez(FEATURES, **output)


def model_values(residualizer, image):
    return np.asarray([
        residualizer.components(image, "reconstruction"),
        np.mean(image[:, 18]) / residualizer.residual_scale,
        residualizer.components(image, "cycle_residual"),
    ], dtype=np.float32)


def build_provenance(seed, real_packed, fake_packed, darg_packed):
    ref_idx, select_idx, _, _, _, _, _ = conditions.c2i.fixed_test_split(seed)
    arrays = {}
    for model in conditions.c2i.MODELS:
        residualizer = ConditionalResidualizer("q").fit(
            [real_packed[model][i] for i in ref_idx],
            [real_packed[model][i] for i in select_idx])
        datasets = {"ImageNet_real": real_packed[model]}
        datasets.update({target: fake_packed[target][model] for target in TARGETS})
        datasets.update({name: images[model] for name, images in darg_packed.items()})
        for name, images in datasets.items():
            values = np.stack([model_values(residualizer, image) for image in images])
            if name == "ImageNet_real":
                center = values[ref_idx].mean(axis=0)
                scale = values[ref_idx].std(axis=0) + 1e-6
            arrays[f"{model}::{name}"] = (values - center) / scale
    np.savez(provenance_path(seed), **arrays)
    return arrays


def stack(arrays, name, indices, bank):
    return np.stack([arrays[f"{model}::{name}"][indices] for model in bank], axis=1)


def component_scores(arrays, name, indices, bank, component):
    return np.max(stack(arrays, name, indices, bank)[:, :, component], axis=1)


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
    for method in ("fusion_plain", "fusion_coverage", "fusion_risk_constrained",
                   "fusion_calibrated_gate", "fusion_quantile_gate"):
        rows = {}
        for seed in SEEDS:
            paired = {}
            for target in TARGETS:
                candidate = np.load(score_path(target, method, seed))
                baseline = np.load(score_path(target, "semantic", seed))
                paired[target] = (candidate["y"], candidate["test"], baseline["test"])
            delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=111000 + seed)
            rows[str(seed)] = {"candidate_minus_semantic_bootstrap": delta, "CI95": interval}
        output[f"{method}_vs_semantic"] = rows
    return output


def decision(results, paired):
    summary = results["summary"]
    method = "fusion_quantile_gate"
    deltas = [a - b for a, b in zip(summary[method]["macro_AUROC_per_seed"],
                                    summary["semantic"]["macro_AUROC_per_seed"])]
    positive = [paired[f"{method}_vs_semantic"][str(seed)]["CI95"][0] > 0 for seed in SEEDS]
    criteria = {
        "mean_delta>=0.005": bool(np.mean(deltas) >= 0.005),
        "at_least_4_of_5_paired_CI_positive": bool(sum(positive) >= 4),
        "TPR@5_noninferior_by_0.005": bool(summary[method]["TPR@5%FPR"] >=
                                           summary["semantic"]["TPR@5%FPR"] - 0.005),
        "max_FPR<=10%": bool(summary[method]["FPR_range"][1] <= 0.10),
    }
    return {"mean_quantile_gate_delta": float(np.mean(deltas)),
            "positive_CI_seeds": int(sum(positive)),
            "coverage_minus_plain": float(summary["fusion_coverage"]["mean"]
                                          - summary["fusion_plain"]["mean"]),
            "quantile_gate_minus_raw_R": float(summary[method]["mean"]
                                               - summary["raw_r"]["mean"]),
            "criteria": criteria, "GO": bool(all(criteria.values()))}


def evaluate():
    clip = np.load(FEATURES)
    real_packed = {model: base.pack("ImageNet_real", model) for model in conditions.c2i.MODELS}
    fake_packed = {target: {model: base.pack(target, model) for model in conditions.c2i.MODELS}
                   for target in TARGETS}
    generators = tuple(dict.fromkeys(gen for gens in TRAIN_BY_TARGET.values() for gen in gens))
    darg_packed = {gen: {model: protocol.c2i.pack(gen, model) for model in conditions.c2i.MODELS}
                   for gen in generators}
    results = {"config": {
        "seeds": SEEDS, "targets": TARGETS, "train_by_target": TRAIN_BY_TARGET,
        "methods": METHODS, "protocol": "strict target-family exclusion in both fake training and reference bank; Q/R only",
        "adapter": "semantic anchor + R/Q/Residual-Q mean/max adapter; zero init; validation fallback",
        "coverage_dropout": "p=0.5 independent reference-model masking during training; full bank validation/test",
        "GO": "macro coverage vs semantic: mean delta>=.005, >=4/5 CI positive, TPR@5 noninferior .005, maxFPR<=.10",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx, _, _, _ = conditions.c2i.fixed_test_split(seed)
        train_idx, val_idx, _ = conditions.c2i.fake_split(seed)
        provenance = dict(np.load(provenance_path(seed))) if os.path.exists(provenance_path(seed)) \
            else build_provenance(seed, real_packed, fake_packed, darg_packed)
        external_perm = np.random.RandomState(7000 + seed).permutation(1000)
        ext_cal_idx, ext_test_idx = external_perm[:500], external_perm[500:]
        seed_result = {}
        for target in TARGETS:
            bank = base.BANKS[target]
            train_gens = TRAIN_BY_TARGET[target]
            semantic_train_x = [clip["ImageNet_real"][ref_idx]]
            semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
            prov_train = [stack(provenance, "ImageNet_real", ref_idx, bank)]
            semantic_val_x = [clip["ImageNet_real"][select_idx]]
            semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
            prov_val = [stack(provenance, "ImageNet_real", select_idx, bank)]
            for generator in train_gens:
                semantic_train_x.append(clip[generator][train_idx])
                semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
                prov_train.append(stack(provenance, generator, train_idx, bank))
                semantic_val_x.append(clip[generator][val_idx])
                semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
                prov_val.append(stack(provenance, generator, val_idx, bank))
            semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
            semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
            prov_train = torch.tensor(np.concatenate(prov_train), dtype=torch.float32)
            semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
            semantic_val_y = np.concatenate(semantic_val_y)
            prov_val = torch.tensor(np.concatenate(prov_val), dtype=torch.float32)
            torch.manual_seed(seed)
            semantic_head, baseline_val_ap = univfd.train_linear(
                semantic_train_x.numpy(), semantic_train_y.numpy(),
                (semantic_val_x.numpy(), semantic_val_y), seed)
            target_result = {"baseline_val_AP": baseline_val_ap, "adapters": {}}
            real_tensor = torch.tensor(clip["ImageNet_real"], dtype=torch.float32)
            fake_tensor = torch.tensor(clip[target], dtype=torch.float32)
            real_prov = stack(provenance, "ImageNet_real", np.arange(1000), bank)
            fake_prov = stack(provenance, target, np.arange(300), bank)
            for method, dropout in (("fusion_plain", False), ("fusion_coverage", True),
                                    ("fusion_risk_constrained", True), ("fusion_calibrated_gate", True),
                                    ("fusion_quantile_gate", True)):
                adapter, info = acdd.train_adapter(
                    semantic_head, semantic_train_x, prov_train, semantic_train_y,
                    semantic_val_x, prov_val, semantic_val_y,
                    seed + (100 if dropout else 0), dropout, provenance_dim=PROVENANCE_DIM,
                    risk_constrained=method == "fusion_risk_constrained")
                active_adapter = adapter
                correction_scale = 1.0
                if method == "fusion_calibrated_gate":
                    enabled, ratio = acdd.calibration_gate(
                        semantic_head, adapter, semantic_val_x[:conditions.c2i.N_SELECT_REAL],
                        prov_val[:conditions.c2i.N_SELECT_REAL])
                    active_adapter = adapter if enabled else None
                    info.update({"gate_enabled": enabled, "correction_ratio": ratio})
                elif method == "fusion_quantile_gate":
                    anchor_scale = acdd.validation_logit(
                        semantic_head, None, semantic_val_x[:conditions.c2i.N_SELECT_REAL],
                        prov_val[:conditions.c2i.N_SELECT_REAL]).std().item()
                    correction_scale, ratio, bound = acdd.quantile_calibration_scale(
                        semantic_head, adapter, real_tensor[ext_cal_idx], real_prov[ext_cal_idx],
                        anchor_scale=anchor_scale)
                    adapted_raw = acdd.validation_logit_scaled(
                        semantic_head, adapter, real_tensor, real_prov, correction_scale)
                    semantic_raw = acdd.validation_logit(
                        semantic_head, None, real_tensor, real_prov)
                    correction = (adapted_raw - semantic_raw)[ext_test_idx]
                    correction_tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                    info.update({"correction_scale": correction_scale,
                                 "correction_ratio": ratio,
                                 "disagreement_bound": bound,
                                 "real_test_correction_tail": correction_tail})
                real_all = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
                fake_all = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
                cal, real, fake = real_all[ext_cal_idx], real_all[ext_test_idx], fake_all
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
                         external_cal_idx=ext_cal_idx, external_test_idx=ext_test_idx)
                target_result["adapters"][method] = info
            for method in ("semantic",):
                real_all = acdd.validation_logit(
                    semantic_head, None, real_tensor, real_prov).sigmoid().numpy()
                fake_all = acdd.validation_logit(
                    semantic_head, None, fake_tensor, fake_prov).sigmoid().numpy()
                cal, real, fake = real_all[ext_cal_idx], real_all[ext_test_idx], fake_all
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
                         external_cal_idx=ext_cal_idx, external_test_idx=ext_test_idx)
            for method, component in (("raw_r", 0), ("residual_q", 2)):
                cal = component_scores(provenance, "ImageNet_real", ext_cal_idx, bank, component)
                real = component_scores(provenance, "ImageNet_real", ext_test_idx, bank, component)
                fake = component_scores(provenance, target, np.arange(300), bank, component)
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
                         external_cal_idx=ext_cal_idx, external_test_idx=ext_test_idx)
            seed_result[target] = target_result
            print(f"seed={seed} target={target} " + "; ".join(
                f"{method}={target_result[method]['AUROC']:.4f}" for method in METHODS), flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "coverage_dropout_external_families_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decision(results, results["paired"])
    with open(os.path.join(OUT, "coverage_dropout_external_families.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("DART_ACDD_STAGE", "evaluate")
    if stage == "features":
        extract_features()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
