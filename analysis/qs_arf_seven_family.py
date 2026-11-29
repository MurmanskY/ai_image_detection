"""QS-ACDD 在 ARForensics 七家族严格留出协议上的验证。"""

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import dart_external_family_p0 as external  # noqa: E402
from analysis import dart_source_control_p0 as source  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_arf_seven_family")
FEATURES = os.path.join(OUT, "clip_features.npz")
SEEDS = (0, 1, 2, 3, 4)
TARGETS = external.TARGETS
METHODS = ("semantic", "fusion_plain", "fusion_coverage", "fusion_quantile_gate")
DARG_GENS = external.DARG_GENS


def score_path(target, method, seed):
    return os.path.join(OUT, f"scores_{target}_{method}_seed{seed}.npz")


def provenance_path(target, seed):
    return os.path.join(OUT, f"provenance_{target}_seed{seed}.npz")


def training_paths():
    paths = {name: external.image_files(os.path.join(external.DATA_ROOT, name))
             for name in ("real",) + TARGETS}
    for generator in DARG_GENS:
        candidates = external.image_files(os.path.join(PROJ, "data", "darg", "darg", "t2i", generator))
        selected = external.family.c2i.selected_indices(len(candidates), generator)
        paths[generator] = [candidates[i] for i in selected]
    return paths


@torch.inference_mode()
def extract_features():
    os.makedirs(OUT, exist_ok=True)
    if "DART_QS_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_QS_GPU"]
        external.family.c2i.acquire_gpu()
    else:
        external.family.c2i.acquire_gpu()
    device = torch.device("cuda:0")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    from torchvision import transforms as T
    transform = T.Compose([
        T.Resize(224), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD),
    ])
    output = {}
    for name, paths in training_paths().items():
        loader = DataLoader(univfd.Images(paths, transform), batch_size=64,
                            num_workers=4, pin_memory=True)
        values = []
        for images in loader:
            values.append(backbone(images.to(device)).float().cpu().numpy())
        output[name] = np.concatenate(values)
        print(f"CLIP {name}: {output[name].shape}", flush=True)
    np.savez(FEATURES, **output)


def build_provenance(target, seed, arf, darg):
    ref_idx, select_idx, _, _, _, _, _ = external.fixed_splits(seed)
    bank = external.available_models(target)
    fake_sources = source.training_fake_sources("current", target)
    data = {model: source.normalize_model(arf, darg, model, ("arf",), ref_idx,
                                          fake_sources, target) for model in bank}
    arrays = {}
    for model in bank:
        residualizers = {
            "q": ConditionalResidualizer("q").fit(
                [data[model]["real", "arf"][i] for i in ref_idx],
                [data[model]["real", "arf"][i] for i in select_idx]),
            "lq": ConditionalResidualizer("lq").fit(
                [data[model]["real", "arf"][i] for i in ref_idx],
                [data[model]["real", "arf"][i] for i in select_idx]),
        }
        datasets = {"real": data[model]["real", "arf"], target: data[model]["target", "arf"]}
        for generator in fake_sources:
            datasets[generator] = data[model]["fake", "darg", generator]
        for name, images in datasets.items():
            values = np.stack([acdd.model_values(residualizers, image) for image in images])
            if name == "real":
                center = values[ref_idx].mean(axis=0)
                scale = values[ref_idx].std(axis=0) + 1e-6
            arrays[f"{model}::{name}"] = (values - center) / scale
    np.savez(provenance_path(target, seed), **arrays)
    return arrays


def stack(arrays, name, indices, bank):
    return np.stack([arrays[f"{model}::{name}"][indices] for model in bank], axis=1)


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
    for method in ("fusion_coverage", "fusion_quantile_gate"):
        rows = {}
        for seed in SEEDS:
            paired = {}
            for target in TARGETS:
                candidate = np.load(score_path(target, method, seed))
                baseline = np.load(score_path(target, "semantic", seed))
                paired[target] = (candidate["y"], candidate["test"], baseline["test"])
            delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=131000 + seed)
            rows[str(seed)] = {"candidate_minus_semantic_bootstrap": delta, "CI95": interval}
        output[f"{method}_vs_semantic"] = rows
    return output


def decision(results, paired):
    summary = results["summary"]
    deltas = [a - b for a, b in zip(summary["fusion_quantile_gate"]["macro_AUROC_per_seed"],
                                    summary["semantic"]["macro_AUROC_per_seed"])]
    positive = [paired["fusion_quantile_gate_vs_semantic"][str(seed)]["CI95"][0] > 0
                for seed in SEEDS]
    criteria = {
        "mean_delta>=0.005": bool(np.mean(deltas) >= 0.005),
        "at_least_4_of_5_paired_CI_positive": bool(sum(positive) >= 4),
        "TPR@5_noninferior_by_0.005": bool(summary["fusion_quantile_gate"]["TPR@5%FPR"] >=
                                           summary["semantic"]["TPR@5%FPR"] - 0.005),
        "max_FPR<=10%": bool(summary["fusion_quantile_gate"]["FPR_range"][1] <= 0.10),
    }
    return {"mean_quantile_delta": float(np.mean(deltas)),
            "positive_CI_seeds": int(sum(positive)),
            "criteria": criteria, "GO": bool(all(criteria.values()))}


def evaluate():
    clip = np.load(FEATURES)
    arf = source.torch_load(os.path.join(external.OUT, "packed_cycle.pt"))
    darg = source.torch_load(os.path.join(source.family.OUT, "packed_cycle.pt"))
    results = {"config": {
        "seeds": SEEDS, "targets": TARGETS, "methods": METHODS,
        "protocol": "strict target fake/reference-bank exclusion; same real/fake splits and quantile shrinkage",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx, train_idx, val_idx, fake_test = external.fixed_splits(seed)
        seed_result = {}
        for target in TARGETS:
            bank = external.available_models(target)
            train_gens = external.training_generators(target)
            provenance = dict(np.load(provenance_path(target, seed))) if os.path.exists(provenance_path(target, seed)) \
                else build_provenance(target, seed, arf, darg)
            semantic_train_x = [clip["real"][ref_idx]]
            semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
            prov_train = [stack(provenance, "real", ref_idx, bank)]
            semantic_val_x = [clip["real"][select_idx]]
            semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
            prov_val = [stack(provenance, "real", select_idx, bank)]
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
            real_tensor = torch.tensor(clip["real"], dtype=torch.float32)
            fake_tensor = torch.tensor(clip[target][fake_test], dtype=torch.float32)
            real_prov = stack(provenance, "real", np.arange(external.N_REAL), bank)
            fake_prov = stack(provenance, target, fake_test, bank)
            for method, dropout in (("fusion_plain", False), ("fusion_coverage", True),
                                    ("fusion_quantile_gate", True)):
                adapter, info = acdd.train_adapter(
                    semantic_head, semantic_train_x, prov_train, semantic_train_y,
                    semantic_val_x, prov_val, semantic_val_y,
                    seed + (100 if dropout else 0), dropout)
                active_adapter = adapter
                correction_scale = 1.0
                if method == "fusion_quantile_gate":
                    anchor_scale = acdd.validation_logit(
                        semantic_head, None, semantic_val_x[:200], prov_val[:200]).std().item()
                    correction_scale, ratio, bound = acdd.quantile_calibration_scale(
                        semantic_head, adapter, real_tensor[cal_idx], real_prov[cal_idx],
                        anchor_scale=anchor_scale)
                    adapted_raw = acdd.validation_logit_scaled(
                        semantic_head, adapter, real_tensor, real_prov, correction_scale)
                    semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
                    correction = (adapted_raw - semantic_raw)[test_idx]
                    tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                    info.update({"correction_scale": correction_scale,
                                 "correction_ratio": ratio,
                                 "disagreement_bound": bound,
                                 "real_test_correction_tail": tail})
                real_all = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
                fake_all = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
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
                target_result["adapters"][method] = info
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
        with open(os.path.join(OUT, "qs_arf_seven_family_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decision(results, results["paired"])
    with open(os.path.join(OUT, "qs_arf_seven_family.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("DART_QS_STAGE", "evaluate")
    if stage == "features":
        extract_features()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
