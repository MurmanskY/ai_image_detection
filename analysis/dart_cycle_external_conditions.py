"""外部 P3 的统一伪条件 likelihood 消融（Lp/LpQ/LpQc）。

原始 P3 real 是未提供可靠类别标签的 ImageNet test 图像，无法直接复现依赖
真实类别条件的 L/LQ/LQc。本脚本不退化使用 fake 文件名标签，而是用同一个
冻结 ResNet-50 为原 reference 和全部 external real/fake 生成伪条件。因此这是
明确标注的适配实验，不是原始 oracle-condition LQ/LQc 的直接外部复证。
"""

import gc
import json
import os
import re
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)
os.environ.setdefault("DART_N_REAL", "1000")
os.environ.setdefault("DART_REF_REAL", "300")
os.environ.setdefault("DART_SELECT_REAL", "200")
os.environ.setdefault("DART_CAL_REAL", "200")

from analysis import dart_c2i_p0 as c2i  # noqa: E402
from analysis import dart_cycle_condition_p0 as p0  # noqa: E402
from analysis import dart_cycle_external_p3 as base  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.dart_p0 import scale_tensor  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_external_conditions")
FEATURE_DIR = os.path.join(OUT, "features")
SEEDS = (0, 1, 2, 3, 4)
DATASETS = ("original_real",) + base.DATASETS
COUNTS = {"original_real": 1000, **base.COUNTS}
METHOD_TO_CONDITION = {
    "raw_r": "raw_r", "residual_q": "q", "residual_lp": "l",
    "residual_lpq": "lq", "residual_lpqc": "lqc",
}
METHODS = tuple(METHOD_TO_CONDITION)
CANDIDATES = ("residual_lp", "residual_lpq", "residual_lpqc")
BOOTSTRAPS = 2000


def source_paths():
    dataset = ImageFolder(os.path.join(c2i.DATA_ROOT, "real"))
    selected = np.random.RandomState(0).choice(
        len(dataset), COUNTS["original_real"], replace=False)
    paths = {"original_real": [dataset.samples[i][0] for i in selected]}
    labels = {"original_real": np.asarray([dataset.samples[i][1] for i in selected])}
    manifest = base.load_manifest()
    for name in base.DATASETS:
        paths[name] = [os.path.join(PROJ, path) for path in manifest[name]]
    return paths, labels


def label_path():
    return os.path.join(OUT, "pseudo_conditions.npz")


class TransformImages(Dataset):
    def __init__(self, paths, transform, conditions=None):
        self.paths, self.transform, self.conditions = paths, transform, conditions

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            transformed = self.transform(image.convert("RGB"))
        if self.conditions is None:
            return transformed
        return transformed, int(self.conditions[index])


@torch.inference_mode()
def generate_labels():
    from torchvision.models import ResNet50_Weights, resnet50

    paths, original_truth = source_paths()
    weights = ResNet50_Weights.IMAGENET1K_V2
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = resnet50(weights=weights).eval().to(device)
    output, diagnostics = {}, {"classifier": "torchvision ResNet50 IMAGENET1K_V2"}
    for dataset in DATASETS:
        loader = DataLoader(TransformImages(paths[dataset], weights.transforms()),
                            batch_size=64, num_workers=4)
        predictions = []
        for images in loader:
            predictions.append(model(images.to(device)).argmax(dim=1).cpu())
        output[dataset] = torch.cat(predictions).numpy().astype(np.int64)
        if dataset == "original_real":
            diagnostics["original_real_top1_vs_ImageFolder"] = float(np.mean(
                output[dataset] == original_truth[dataset]))
        elif dataset != "ImageNet_real":
            oracle = np.asarray([int(re.search(r"class_(\d+)", os.path.basename(path)).group(1))
                                 for path in paths[dataset]])
            diagnostics[f"{dataset}_agreement_diagnostic_not_used"] = float(np.mean(
                output[dataset] == oracle))
        print(f"pseudo conditions {dataset}: {len(output[dataset])}", flush=True)
    np.savez(label_path(), **output)
    diagnostics["protocol"] = "same frozen classifier for original reference and every external real/fake"
    with open(os.path.join(OUT, "pseudo_condition_diagnostics.json"), "w") as f:
        json.dump(diagnostics, f, indent=2)
    print(json.dumps(diagnostics, indent=2), flush=True)
    del model
    torch.cuda.empty_cache()


def feature_path(dataset, model):
    return os.path.join(FEATURE_DIR, f"dataset={dataset}_model={model}.pt")


def shard_path(dataset, model, start):
    return feature_path(dataset, model) + f".shard{start:05d}.pt"


def cached_count(dataset, model):
    path = feature_path(dataset, model)
    if not os.path.exists(path):
        return 0
    features = torch.load(path, map_location="cpu", weights_only=False)
    return len(features["diff"]) if "diff" in features else 0


def likelihood_batch_size(model):
    default = 4 if model.startswith("llamagen") else 2 if model.startswith("rar") else 1
    return int(os.environ.get("DART_CONDITION_BATCH", default))


@torch.inference_mode()
def extract_model(model):
    if "DART_CONDITION_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_CONDITION_GPU"]
        base.acquire_gpu()
    else:
        c2i.acquire_gpu()
    wrapper = c2i.load_model_wrapper(model)
    try:
        paths, _ = source_paths()
        conditions = np.load(label_path())
        for dataset in DATASETS:
            expected = COUNTS[dataset]
            if cached_count(dataset, model) >= expected:
                continue
            for start in range(0, expected, base.SHARD_SIZE):
                end = min(start + base.SHARD_SIZE, expected)
                shard = shard_path(dataset, model, start)
                if os.path.exists(shard):
                    continue
                loader = DataLoader(TransformImages(
                    paths[dataset][start:end], wrapper.transform,
                    conditions[dataset][start:end]), batch_size=likelihood_batch_size(model),
                    num_workers=4, pin_memory=True)
                rows = []
                for images, condition in loader:
                    images = images.to(wrapper.device, non_blocking=True)
                    condition = condition.to(wrapper.device, non_blocking=True)
                    gt = wrapper.get_gt_idx(image_B3HW=images)
                    logits = wrapper.get_logits(gt_idx_BL=gt["gt_idx_BL"], condition_B=condition)
                    llh = wrapper.get_gt_llh(logits_BLX=logits, gt_idx_BL=gt["gt_idx_BL"])
                    rows.append((llh["cond_gt_llh_BL"] - llh["uncond_gt_llh_BL"]).cpu())
                output = {"diff": torch.cat(rows)}
                if len(output["diff"]) != end - start:
                    raise ValueError(f"incomplete {dataset}/{model}/{start}")
                torch.save(output, shard + ".tmp")
                os.replace(shard + ".tmp", shard)
                print(f"extracted {dataset}/{model} [{start}:{end}]", flush=True)
            shards = [torch.load(shard_path(dataset, model, start), map_location="cpu",
                                 weights_only=False) for start in range(0, expected, base.SHARD_SIZE)]
            output = {"diff": torch.cat([shard["diff"] for shard in shards])}
            if hasattr(wrapper, "scale_lengths"):
                output["scale_lengths"] = wrapper.scale_lengths
            if not torch.isfinite(output["diff"]).all():
                raise ValueError(f"non-finite likelihood: {dataset}/{model}")
            torch.save(output, feature_path(dataset, model) + ".tmp")
            os.replace(feature_path(dataset, model) + ".tmp", feature_path(dataset, model))
            print(f"completed {dataset}/{model}: {expected}", flush=True)
    finally:
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()


def quant_to_scales(quant, lengths):
    return np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])


def pack_original(model):
    likelihood = torch.load(feature_path("original_real", model), map_location="cpu", weights_only=False)
    raw = c2i.load_c2i("real", model)
    diff = likelihood["diff"].float().numpy()
    lengths = likelihood.get("scale_lengths") or [diff.shape[1]]
    quant = quant_to_scales(raw["quant_err"][:1000].float().numpy(), lengths)
    rec_key = "rec_err" if "rec_err" in raw else "aeroblade"
    rec = raw[rec_key][:1000].float().numpy()
    return scale_tensor(diff, lengths, quant, rec)


def pack_external(dataset, model):
    likelihood = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
    raw = torch.load(base.feature_path(dataset, model), map_location="cpu", weights_only=False)
    diff = likelihood["diff"].float().numpy()
    lengths = likelihood.get("scale_lengths") or [diff.shape[1]]
    quant = quant_to_scales(raw["quant_err"].float().numpy(), lengths)
    rec = raw["rec_err"].float().numpy()
    return scale_tensor(diff, lengths, quant, rec)


def score_path(bank_mode, target, method, seed):
    return os.path.join(OUT, f"scores_{bank_mode}_{target}_{method}_seed{seed}.npz")


def bank_score(residualizers, bank, packed, target, indices, method):
    values = []
    for model in bank:
        residualizer = residualizers[model][method]
        component = "reconstruction" if method == "raw_r" else "cycle_residual"
        values.append([residualizer.components(packed[model][target][i], component) for i in indices])
    return np.max(np.stack(values, axis=1), axis=1)


def summarize(results):
    summary = {}
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        bank_summary = {}
        for method in METHODS:
            macro, fprs, uppers = [], [], []
            tprs = {level: [] for level in ("0.1", "1", "5")}
            per_target = {target: [] for target in base.TARGETS}
            for seed in SEEDS:
                entries = [results["seeds"][str(seed)][bank_mode][target][method]
                           for target in base.TARGETS]
                macro.append(float(np.mean([entry["AUROC"] for entry in entries])))
                for target, entry in zip(base.TARGETS, entries):
                    per_target[target].append(entry["AUROC"])
                fprs.extend(entry["FPR"] for entry in entries)
                uppers.extend(entry["FPR_one_sided_95_upper"] for entry in entries)
                for level in tprs:
                    tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
            bank_summary[method] = {
                "macro_AUROC_per_seed": macro, "mean": float(np.mean(macro)),
                "std": float(np.std(macro, ddof=1)),
                "per_target_mean_AUROC": {target: float(np.mean(values))
                                          for target, values in per_target.items()},
                "FPR_range": [min(fprs), max(fprs)], "worst_FPR_one_sided_95_upper": max(uppers),
                **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
            }
        summary[bank_mode] = bank_summary
    return summary


def paired_tests():
    output = {}
    comparisons = [(method, "raw_r") for method in CANDIDATES]
    comparisons += [("residual_lpq", "residual_q"), ("residual_lpqc", "residual_lpq")]
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        for method, reference in comparisons:
            rows = {}
            for seed in SEEDS:
                paired = {}
                for target in base.TARGETS:
                    candidate = np.load(score_path(bank_mode, target, method, seed))
                    baseline = np.load(score_path(bank_mode, target, reference, seed))
                    paired[target] = (candidate["y"], candidate["test"], baseline["test"])
                delta, interval = paired_boot_macro_fast(paired, n_boot=BOOTSTRAPS, seed=81000 + seed)
                rows[str(seed)] = {"candidate_minus_reference_bootstrap": delta, "CI95": interval}
            output[f"{bank_mode}::{method}_vs_{reference}"] = rows
    return output


def decisions(results, paired):
    summary = results["summary"]["bank_excluded"]
    output = {}
    for method in CANDIDATES:
        deltas = [a - b for a, b in zip(summary[method]["macro_AUROC_per_seed"],
                                        summary["raw_r"]["macro_AUROC_per_seed"])]
        rows = paired[f"bank_excluded::{method}_vs_raw_r"]
        positive = [rows[str(seed)]["CI95"][0] > 0 for seed in SEEDS]
        criteria = {
            "mean_delta>0": bool(np.mean(deltas) > 0),
            "at_least_4_of_5_paired_CI_positive": bool(sum(positive) >= 4),
            "TPR@5_noninferior_by_0.005": bool(summary[method]["TPR@5%FPR"] >=
                                               summary["raw_r"]["TPR@5%FPR"] - 0.005),
            "max_FPR<=10%": bool(summary[method]["FPR_range"][1] <= 0.10),
        }
        output[method] = {"mean_delta_vs_raw": float(np.mean(deltas)),
                          "paired_seed_delta_CI95": p0.mean_ci(deltas),
                          "positive_bootstrap_CI_seeds": int(sum(positive)),
                          "criteria": criteria, "GO": bool(all(criteria.values()))}
    return {"bank_excluded": output, "primary_LpQ_GO": output["residual_lpq"]["GO"],
            "note": "adapted pseudo-condition experiment; not direct oracle L/LQ/LQc validation"}


def replication_check():
    errors = []
    for seed in base.SEEDS:
        for bank_mode in ("bank_excluded", "full_reference_bank"):
            for target in base.TARGETS:
                for method in ("raw_r", "residual_q"):
                    current = np.load(score_path(bank_mode, target, method, seed))["test"]
                    saved = np.load(os.path.join(
                        base.OUT, f"scores_{bank_mode}_{target}_{method}_seed{seed}.npz"))["test"]
                    errors.append(float(np.max(np.abs(current - saved))))
    return max(errors)


def evaluate():
    original = {model: pack_original(model) for model in c2i.MODELS}
    packed = {model: {dataset: pack_external(dataset, model) for dataset in base.DATASETS}
              for model in c2i.MODELS}
    with open(os.path.join(OUT, "pseudo_condition_diagnostics.json")) as f:
        label_diagnostics = json.load(f)
    results = {"config": {
        "seeds": SEEDS, "methods": METHOD_TO_CONDITION, "aggregation": "max",
        "external_calibration": 500, "external_test_real": 500, "external_test_fake": 300,
        "protocol": "uniform frozen ResNet-50 pseudo conditions for original reference and all external images",
        "direct_oracle_LQ_status": "blocked: external ImageNet test real lacks verified true class labels",
        "primary_GO": "LpQ vs Raw R under target-family exclusion; positive mean, >=4/5 CI>0, TPR@5 noninferior .005, maxFPR<=.10",
        "label_diagnostics": label_diagnostics, "paired_bootstraps": BOOTSTRAPS,
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, _, _, _, _, _ = c2i.fixed_test_split(seed)
        residualizers, diagnostics = {}, {}
        for model in c2i.MODELS:
            reference = [original[model][i] for i in ref_idx]
            selection = [original[model][i] for i in select_idx]
            residualizers[model] = {method: ConditionalResidualizer(condition).fit(reference, selection)
                                    for method, condition in METHOD_TO_CONDITION.items()}
            diagnostics[model] = {method: residualizers[model][method].selection_r2 for method in METHODS}
        permutation = np.random.RandomState(7000 + seed).permutation(1000)
        cal_idx, test_idx, fake_idx = permutation[:500], permutation[500:], np.arange(300)
        seed_result = {"bank_excluded": {}, "full_reference_bank": {}, "selection_R2": diagnostics}
        for bank_mode in ("bank_excluded", "full_reference_bank"):
            for target in base.TARGETS:
                bank = base.BANKS[target] if bank_mode == "bank_excluded" else tuple(c2i.MODELS)
                target_result = {}
                for method in METHODS:
                    cal = bank_score(residualizers, bank, packed, "ImageNet_real", cal_idx, method)
                    real = bank_score(residualizers, bank, packed, "ImageNet_real", test_idx, method)
                    fake = bank_score(residualizers, bank, packed, target, fake_idx, method)
                    tau = conformal_tau(cal)
                    y = np.array([0] * 500 + [1] * 300)
                    scores = np.concatenate([real, fake])
                    target_result[method] = metric(y, scores, 500, tau)
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    target_result[method].update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, 500, z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 300,
                    })
                    np.savez(score_path(bank_mode, target, method, seed), y=y, test=scores,
                             cal=cal, threshold=tau, models=np.array(bank),
                             external_cal_idx=cal_idx, external_test_idx=test_idx)
                seed_result[bank_mode][target] = target_result
                print(f"seed={seed} {bank_mode} target={target} " + "; ".join(
                    f"{method}={target_result[method]['AUROC']:.4f}" for method in METHODS), flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "external_conditions_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decisions(results, results["paired"])
    results["replication_max_score_error_raw_q"] = replication_check()
    with open(os.path.join(OUT, "external_conditions.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)
    print("replication error", results["replication_max_score_error_raw_q"], flush=True)


def main():
    os.makedirs(FEATURE_DIR, exist_ok=True)
    stage = os.environ.get("DART_CONDITION_STAGE", "evaluate")
    if stage == "labels":
        generate_labels()
    elif stage == "features":
        if not os.path.exists(label_path()):
            raise FileNotFoundError("run DART_CONDITION_STAGE=labels first")
        models = tuple(os.environ.get("DART_CONDITION_MODELS", ",".join(c2i.MODELS)).split(","))
        for model in models:
            extract_model(model)
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
