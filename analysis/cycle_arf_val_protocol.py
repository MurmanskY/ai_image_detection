"""ARForensics 官方 validation 的原始 L/Q/LQ/LQc、PRADA 与大校准验证。"""

import gc
import json
import os
import re
import sys
import zipfile

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)
os.environ.setdefault("DART_N_REAL", "1000")
os.environ.setdefault("DART_REF_REAL", "300")
os.environ.setdefault("DART_SELECT_REAL", "200")
os.environ.setdefault("DART_CAL_REAL", "200")

from analysis import dart_c2i_p0 as c2i  # noqa: E402
from analysis import dart_cycle_condition_p0 as p0  # noqa: E402
from analysis import dart_cycle_external_p3 as gpu_protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.dart_p0 import scale_tensor  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.scale_p0 import prada_score  # noqa: E402
from prada.metrics import aeroblade  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "cycle_arf_val_protocol")
FEATURE_DIR = os.path.join(OUT, "features")
DATA_ROOT = os.path.join(PROJ, "data", "ARForensics", "val_large")
ZIP = os.path.join(PROJ, "data", "ARForensics_download", "val", "ARForensics_val.zip")
VAL_LABELS = os.path.join(PROJ, "data", "provenance_eval", "ILSVRC2012_val_caffe_labels.txt")
SEEDS = (0, 1, 2, 3, 4)
N_REAL, N_FAKE = 6000, 1000
N_REF, N_SELECT, N_CAL = 300, 200, 3000
N_TEST_REAL = N_REAL - N_REF - N_SELECT - N_CAL
DATASETS = ("arf_val_real", "arf_val_fake")
COUNTS = {"arf_val_real": N_REAL, "arf_val_fake": N_FAKE}
UNKNOWN_BANK = ("var_d20", "var_d30", "rar_l")
METHOD_TO_CONDITION = {"raw_r": "raw_r", "residual_q": "q", "residual_l": "l",
                       "residual_lq": "lq", "residual_lqc": "lqc"}
METHODS = tuple(METHOD_TO_CONDITION)
CANDIDATES = ("residual_l", "residual_lq", "residual_lqc")


class ConditionalImages(Dataset):
    def __init__(self, paths, conditions, transform):
        self.paths, self.conditions, self.transform = paths, conditions, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            transformed = self.transform(image.convert("RGB"))
        return transformed, int(self.conditions[index])


def val_labels():
    output = {}
    for line in open(VAL_LABELS):
        name, label = line.split()
        match = re.search(r"ILSVRC2012_val_(\d+)\.JPEG", name)
        if match:
            output[int(match.group(1))] = int(label)
    if len(output) != 50000:
        raise ValueError("incomplete ImageNet validation labels")
    return output


def arf_local_basenames():
    names = set()
    for split in ("train", "val"):
        for label in ("0_real", "1_fake"):
            root = os.path.join(PROJ, "data", "ARForensics", split, label)
            if os.path.isdir(root):
                names.update(os.listdir(root))
    return names


def prepare():
    os.makedirs(OUT, exist_ok=True)
    manifest_path = os.path.join(OUT, "manifest.json")
    if os.path.exists(manifest_path):
        return json.load(open(manifest_path))
    labels = val_labels()
    rng = np.random.RandomState(20261129)
    selected, audit = {}, {"note": "no local ARF-trained UnivFD checkpoint is used; all fitting uses disjoint external splits"}
    with zipfile.ZipFile(ZIP) as archive:
        entries = {"arf_val_real": [], "arf_val_fake": []}
        for name in archive.namelist():
            if "/0_real/" in name and name.lower().endswith((".jpg", ".jpeg", ".png")):
                entries["arf_val_real"].append(name)
            elif "/1_fake/" in name and name.lower().endswith((".jpg", ".jpeg", ".png")):
                entries["arf_val_fake"].append(name)
        clean_real = sorted(entries["arf_val_real"])
        clean_fake = sorted(entries["arf_val_fake"])
        audit.update({"candidate_real": len(clean_real), "candidate_fake": len(clean_fake)})
        for dataset, candidates, count in (("arf_val_real", clean_real, N_REAL),
                                           ("arf_val_fake", clean_fake, N_FAKE)):
            if len(candidates) < count:
                raise ValueError(f"not enough clean images for {dataset}: {len(candidates)}")
            indices = np.sort(rng.choice(len(candidates), count, replace=False))
            split = "0_real" if dataset == "arf_val_real" else "1_fake"
            destination = os.path.join(DATA_ROOT, split)
            os.makedirs(destination, exist_ok=True)
            selected[dataset] = []
            for index in indices:
                entry = candidates[index]
                basename = os.path.basename(entry)
                path = os.path.join(destination, basename)
                if not os.path.exists(path):
                    with archive.open(entry) as src, open(path, "wb") as dst:
                        dst.write(src.read())
                if dataset == "arf_val_real":
                    image_id = int(re.search(r"ILSVRC2012_val_(\d+)", basename).group(1))
                    condition = labels[image_id]
                else:
                    condition = int(re.search(r"class_(\d+)", basename).group(1))
                selected[dataset].append({
                    "path": os.path.relpath(path, PROJ), "condition": condition,
                    "zip_entry": entry,
                })
    with open(os.path.join(OUT, "data_leakage_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    with open(manifest_path, "w") as f:
        json.dump(selected, f, indent=2)
    return selected


def source_data():
    manifest = prepare()
    paths, conditions = {}, {}
    for dataset in DATASETS:
        paths[dataset] = [os.path.join(PROJ, row["path"]) for row in manifest[dataset]]
        conditions[dataset] = np.asarray([row["condition"] for row in manifest[dataset]], dtype=np.int64)
    return paths, conditions


def feature_path(dataset, model):
    return os.path.join(FEATURE_DIR, f"dataset={dataset}_model={model}.pt")


def shard_path(dataset, model, start):
    return feature_path(dataset, model) + f".shard{start:05d}.pt"


def cached_count(dataset, model):
    path = feature_path(dataset, model)
    if not os.path.exists(path):
        return 0
    features = torch.load(path, map_location="cpu", weights_only=False)
    required = ("cond_gt_llh_BL", "uncond_gt_llh_BL", "quant_err", "rec_err")
    return len(features["rec_err"]) if all(key in features for key in required) else 0


def batch_size(model):
    default = 4 if model.startswith("llamagen") else 2 if model.startswith("rar") else 1
    return int(os.environ.get("DART_VAL_BATCH", default))


def active_datasets():
    names = tuple(os.environ.get("DART_VAL_DATASETS", ",".join(DATASETS)).split(","))
    if any(name not in DATASETS for name in names):
        raise ValueError(f"unknown dataset selection: {names}")
    return names


@torch.inference_mode()
def extract_model(model):
    if "DART_VAL_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_VAL_GPU"]
        gpu_protocol.acquire_gpu()
    else:
        c2i.acquire_gpu()
    wrapper = c2i.load_model_wrapper(model)
    try:
        paths, conditions = source_data()
        for dataset in active_datasets():
            expected = COUNTS[dataset]
            if cached_count(dataset, model) >= expected:
                continue
            for start in range(0, expected, 100):
                end = min(start + 100, expected)
                shard = shard_path(dataset, model, start)
                if os.path.exists(shard):
                    continue
                loader = DataLoader(ConditionalImages(
                    paths[dataset][start:end], conditions[dataset][start:end], wrapper.transform),
                    batch_size=batch_size(model), num_workers=4, pin_memory=True)
                rows = []
                for images, condition in loader:
                    images = images.to(wrapper.device, non_blocking=True)
                    condition = condition.to(wrapper.device, non_blocking=True)
                    gt = wrapper.get_gt_idx(image_B3HW=images)
                    logits = wrapper.get_logits(gt_idx_BL=gt["gt_idx_BL"], condition_B=condition)
                    output = wrapper.get_gt_llh(logits_BLX=logits, gt_idx_BL=gt["gt_idx_BL"])
                    reconstruction = wrapper.get_ae_rec_and_quant_error(image_B3HW=images)
                    output["quant_err"] = -reconstruction["quant_err_BL"]
                    output["rec_err"] = -aeroblade(
                        images, reconstruction["rec_B3HW"], net_type="vgg", reduction="none",
                        normalize=wrapper.range_after_transform == (0, 1)).reshape(-1)
                    rows.append({key: value.cpu() for key, value in output.items()})
                shard_output = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
                if len(shard_output["rec_err"]) != end - start:
                    raise ValueError(f"incomplete shard {dataset}/{model}/{start}")
                torch.save(shard_output, shard + ".tmp")
                os.replace(shard + ".tmp", shard)
                print(f"extracted {dataset}/{model} [{start}:{end}]", flush=True)
            shards = [torch.load(shard_path(dataset, model, start), map_location="cpu",
                                 weights_only=False) for start in range(0, expected, 100)]
            output = {key: torch.cat([shard[key] for shard in shards]) for key in shards[0]}
            if hasattr(wrapper, "scale_lengths"):
                output["scale_lengths"] = wrapper.scale_lengths
            for key in ("cond_gt_llh_BL", "uncond_gt_llh_BL", "quant_err", "rec_err"):
                if not torch.isfinite(output[key]).all():
                    raise ValueError(f"non-finite features: {dataset}/{model}/{key}")
            torch.save(output, feature_path(dataset, model) + ".tmp")
            os.replace(feature_path(dataset, model) + ".tmp", feature_path(dataset, model))
            print(f"completed {dataset}/{model}: {expected}", flush=True)
    finally:
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()


def pack(dataset, model):
    features = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
    diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()
    lengths = features.get("scale_lengths") or [diff.shape[1]]
    quant = features["quant_err"].float().numpy()
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    rec = features["rec_err"].float().numpy()
    return scale_tensor(diff, lengths, quant, rec)


def score_path(bank_mode, method, seed):
    return os.path.join(OUT, f"scores_{bank_mode}_{method}_seed{seed}.npz")


def external_split(seed):
    permutation = np.random.RandomState(8000 + seed).permutation(N_REAL)
    reference = permutation[:N_REF]
    selection = permutation[N_REF:N_REF + N_SELECT]
    calibration = permutation[N_REF + N_SELECT:N_REF + N_SELECT + N_CAL]
    test = permutation[N_REF + N_SELECT + N_CAL:]
    return reference, selection, calibration, test


def residual_bank_score(residualizers, bank, packed, dataset, indices, method):
    values = []
    for model in bank:
        residualizer = residualizers[model][method]
        component = "reconstruction" if method == "raw_r" else "cycle_residual"
        values.append([residualizer.components(packed[model][i], component) for i in indices])
    return np.max(np.stack(values, axis=1), axis=1)


def prada_bank_score(cache, bank, dataset, indices):
    values = np.stack([cache[model][dataset][indices] for model in bank], axis=1)
    return np.max(values, axis=1)


def summarize(results):
    summary = {}
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        bank_summary = {}
        for method in METHODS + ("prada",):
            aucs, fprs, uppers = [], [], []
            tprs = {level: [] for level in ("0.1", "1", "5")}
            for seed in SEEDS:
                entry = results["seeds"][str(seed)][bank_mode][method]
                aucs.append(entry["AUROC"])
                fprs.append(entry["FPR"])
                uppers.append(entry["FPR_one_sided_95_upper"])
                for level in tprs:
                    tprs[level].append(entry[f"TPR@{level}%FPR"])
            bank_summary[method] = {
                "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)), "FPR_range": [min(fprs), max(fprs)],
                "worst_FPR_one_sided_95_upper": max(uppers),
                **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
            }
        summary[bank_mode] = bank_summary
    return summary


def paired_tests():
    output = {}
    comparisons = [(method, "raw_r") for method in CANDIDATES]
    comparisons += [("residual_lq", "residual_q"), ("residual_lqc", "residual_lq"),
                    ("residual_lq", "prada"), ("residual_lqc", "prada")]
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        for method, reference in comparisons:
            rows = {}
            for seed in SEEDS:
                candidate = np.load(score_path(bank_mode, method, seed))
                baseline = np.load(score_path(bank_mode, reference, seed))
                paired = {"LlamaGen": (candidate["y"], candidate["test"], baseline["test"])}
                delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=91000 + seed)
                rows[str(seed)] = {"candidate_minus_reference_bootstrap": delta, "CI95": interval}
            output[f"{bank_mode}::{method}_vs_{reference}"] = rows
    return output


def decisions(results, paired):
    summary = results["summary"]["bank_excluded"]
    output = {}
    for method in CANDIDATES:
        deltas = [a - b for a, b in zip(summary[method]["AUROC_per_seed"],
                                        summary["raw_r"]["AUROC_per_seed"])]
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
    return {"bank_excluded": output, "primary_LQ_GO": output["residual_lq"]["GO"]}


def evaluate():
    packed = {model: pack("arf_val_real", model) for model in c2i.MODELS}
    packed_fake = {model: pack("arf_val_fake", model) for model in c2i.MODELS}
    prada_cache = {}
    for model in c2i.MODELS:
        features = {dataset: torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
                    for dataset in DATASETS}
        prada_cache[model] = {dataset: prada_score(features[dataset], model) for dataset in DATASETS}
    results = {"config": {
        "seeds": SEEDS, "methods": METHOD_TO_CONDITION, "models": c2i.MODELS,
        "unknown_bank": UNKNOWN_BANK, "aggregation": "max", "real": N_REAL, "fake": N_FAKE,
        "reference": N_REF, "selection": N_SELECT, "calibration": N_CAL,
        "test_real": N_TEST_REAL, "test_fake": N_FAKE,
        "protocol": "direct true ImageNet conditions; disjoint ARF validation reference/selection/calibration/test; LlamaGen-family bank exclusion",
        "example": True, "example_scope": "6000 real/1000 fake from official 10000+10000 validation",
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx = external_split(seed)
        residualizers, diagnostics = {}, {}
        for model in c2i.MODELS:
            reference = [packed[model][i] for i in ref_idx]
            selection = [packed[model][i] for i in select_idx]
            residualizers[model] = {method: ConditionalResidualizer(condition).fit(reference, selection)
                                    for method, condition in METHOD_TO_CONDITION.items()}
            diagnostics[model] = {method: residualizers[model][method].selection_r2 for method in METHODS}
        fake_idx = np.arange(N_FAKE)
        seed_result = {"selection_R2": diagnostics}
        for bank_mode, bank in (("bank_excluded", UNKNOWN_BANK),
                                ("full_reference_bank", tuple(c2i.MODELS))):
            bank_result = {}
            for method in METHODS:
                cal = residual_bank_score(residualizers, bank, packed, "arf_val_real", cal_idx, method)
                real = residual_bank_score(residualizers, bank, packed, "arf_val_real", test_idx, method)
                fake = residual_bank_score(residualizers, bank, packed_fake, "arf_val_fake", fake_idx, method)
                tau = conformal_tau(cal)
                y = np.array([0] * len(real) + [1] * len(fake))
                scores = np.concatenate([real, fake])
                bank_result[method] = metric(y, scores, len(real), tau)
                fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                bank_result[method].update({
                    "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                })
                np.savez(score_path(bank_mode, method, seed), y=y, test=scores, cal=cal,
                         threshold=tau, models=np.array(bank), external_cal_idx=cal_idx,
                         external_test_idx=test_idx)
            cal = prada_bank_score(prada_cache, bank, "arf_val_real", cal_idx)
            real = prada_bank_score(prada_cache, bank, "arf_val_real", test_idx)
            fake = prada_bank_score(prada_cache, bank, "arf_val_fake", fake_idx)
            tau = conformal_tau(cal)
            y = np.array([0] * len(real) + [1] * len(fake))
            scores = np.concatenate([real, fake])
            bank_result["prada"] = metric(y, scores, len(real), tau)
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            bank_result["prada"].update({
                "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
            })
            np.savez(score_path(bank_mode, "prada", seed), y=y, test=scores, cal=cal,
                     threshold=tau, models=np.array(bank), external_cal_idx=cal_idx,
                     external_test_idx=test_idx)
            seed_result[bank_mode] = bank_result
            print(f"seed={seed} {bank_mode} " + "; ".join(
                f"{method}={bank_result[method]['AUROC']:.4f}"
                for method in METHODS + ("prada",)), flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "cycle_arf_val_protocol_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decisions(results, results["paired"])
    with open(os.path.join(OUT, "cycle_arf_val_protocol.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    os.makedirs(FEATURE_DIR, exist_ok=True)
    stage = os.environ.get("DART_VAL_STAGE", "evaluate")
    if stage == "prepare":
        manifest = prepare()
        print({key: len(value) for key, value in manifest.items()}, flush=True)
    elif stage == "features":
        models = tuple(os.environ.get("DART_VAL_MODELS", ",".join(c2i.MODELS)).split(","))
        for model in models:
            extract_model(model)
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
