"""P3：独立 provenance_eval real/fake 的 Q-conditioned cycle residual 验证。

P0 显示 LQc 相对 Q-only 仅有很小且不稳定增益，因此本阶段使用不依赖类别
标签或文本提示的 E[R|Q]。外部真实 calibration/test 完全互斥；测试家族对应
参考模型从 bank 排除。特征仅含 VQ quantization 与 decoder reconstruction。
"""

import gc
import json
import os
import subprocess
import sys
import time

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
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.dart_p0 import scale_tensor  # noqa: E402
from analysis.mpid_p0 import wait_for_gpu  # noqa: E402
from prada.metrics import aeroblade  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "dart_cycle_external_p3")
FEATURE_DIR = os.path.join(OUT, "features")
DATA_ROOT = os.path.join(PROJ, "data", "provenance_eval")
DATASETS = ("ImageNet_real", "LlamaGen_fake", "RAR_fake", "VAR_fake")
TARGETS = DATASETS[1:]
COUNTS = {"ImageNet_real": 1000, "LlamaGen_fake": 300, "RAR_fake": 300, "VAR_fake": 300}
SEEDS = (0, 1, 2)
METHODS = ("raw_r", "residual_q")
BANKS = {
    "LlamaGen_fake": ("var_d20", "var_d30", "rar_l"),
    "RAR_fake": ("var_d20", "var_d30", "llamagen_b256", "llamagen_l256"),
    "VAR_fake": ("llamagen_b256", "llamagen_l256", "rar_l"),
}
SHARD_SIZE = 100


class FlatImages(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def image_files(dataset):
    root = os.path.join(DATA_ROOT, dataset)
    return sorted(os.path.join(root, name) for name in os.listdir(root)
                  if name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))


def prepare():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(20261128)
    manifest = {}
    for dataset in DATASETS:
        paths = image_files(dataset)
        count = COUNTS[dataset]
        if len(paths) < count:
            raise ValueError(f"{dataset}: need {count}, found {len(paths)}")
        indices = np.sort(rng.choice(len(paths), count, replace=False))
        manifest[dataset] = [os.path.relpath(paths[i], PROJ) for i in indices]
    with open(os.path.join(OUT, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_manifest():
    path = os.path.join(OUT, "manifest.json")
    return json.load(open(path)) if os.path.exists(path) else prepare()


def feature_path(dataset, model):
    return os.path.join(FEATURE_DIR, f"dataset={dataset}_model={model}.pt")


def shard_path(dataset, model, start):
    return feature_path(dataset, model) + f".shard{start:05d}.pt"


def cached_count(dataset, model):
    path = feature_path(dataset, model)
    if not os.path.exists(path):
        return 0
    features = torch.load(path, map_location="cpu", weights_only=False)
    if not all(key in features for key in ("quant_err", "rec_err")):
        return 0
    return len(features["rec_err"])


def acquire_gpu():
    if "DART_P3_GPU" not in os.environ:
        c2i.acquire_gpu()
        return
    gpu = int(os.environ["DART_P3_GPU"])
    required = int(os.environ.get("DART_P3_MIN_FREE", "12000"))
    while True:
        output = subprocess.check_output([
            "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.total,memory.used",
            "--format=csv,noheader,nounits"]).decode().strip()
        total, used = (int(value) for value in output.split(","))
        free = total - used
        print(f"[gpu-wait] GPU{gpu} 空闲 {free}MiB (需要 {required}MiB)", flush=True)
        if free >= required:
            os.environ["DART_GPU"] = str(gpu)
            c2i.acquire_gpu()
            return
        time.sleep(240)


@torch.no_grad()
def extract_model(model):
    acquire_gpu()
    wrapper = c2i.load_model_wrapper(model)
    try:
        manifest = load_manifest()
        for dataset in DATASETS:
            expected = COUNTS[dataset]
            if cached_count(dataset, model) >= expected:
                continue
            paths = [os.path.join(PROJ, path) for path in manifest[dataset]]
            for start in range(0, expected, SHARD_SIZE):
                end = min(start + SHARD_SIZE, expected)
                shard = shard_path(dataset, model, start)
                if os.path.exists(shard):
                    continue
                loader = DataLoader(FlatImages(paths[start:end], wrapper.transform),
                                    batch_size=c2i.rec_batch_size(model), num_workers=4,
                                    pin_memory=True)
                quant_values, rec_values = [], []
                for image in loader:
                    image = image.to(wrapper.device, non_blocking=True)
                    reconstruction = wrapper.get_ae_rec_and_quant_error(image_B3HW=image)
                    quant_values.append(-reconstruction["quant_err_BL"].cpu())
                    rec_values.append(-aeroblade(
                        image, reconstruction["rec_B3HW"], net_type="vgg", reduction="none",
                        normalize=wrapper.range_after_transform == (0, 1)).cpu().reshape(-1))
                output = {"quant_err": torch.cat(quant_values), "rec_err": torch.cat(rec_values)}
                if len(output["rec_err"]) != end - start:
                    raise ValueError(f"incomplete shard {dataset}/{model}/{start}")
                torch.save(output, shard + ".tmp")
                os.replace(shard + ".tmp", shard)
                print(f"extracted {dataset}/{model} [{start}:{end}]", flush=True)
            shards = [torch.load(shard_path(dataset, model, start), map_location="cpu",
                                 weights_only=False) for start in range(0, expected, SHARD_SIZE)]
            output = {key: torch.cat([shard[key] for shard in shards]) for key in ("quant_err", "rec_err")}
            if hasattr(wrapper, "scale_lengths"):
                output["scale_lengths"] = wrapper.scale_lengths
            if not torch.isfinite(output["quant_err"]).all() or not torch.isfinite(output["rec_err"]).all():
                raise ValueError(f"non-finite features: {dataset}/{model}")
            torch.save(output, feature_path(dataset, model) + ".tmp")
            os.replace(feature_path(dataset, model) + ".tmp", feature_path(dataset, model))
            print(f"completed {dataset}/{model}: {expected}", flush=True)
    finally:
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()


def pack(dataset, model):
    features = torch.load(feature_path(dataset, model), map_location="cpu", weights_only=False)
    quant = features["quant_err"].float().numpy()
    rec = features["rec_err"].float().numpy()
    lengths = features.get("scale_lengths") or [quant.shape[1]]
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    diff = np.zeros((len(quant), sum(lengths)), dtype=np.float32)
    return scale_tensor(diff, lengths, quant, rec)


def bank_score(residualizers, bank, packed, dataset, indices, method):
    model_scores = []
    for model in bank:
        residualizer = residualizers[model][method]
        component = "reconstruction" if method == "raw_r" else "cycle_residual"
        model_scores.append([residualizer.components(packed[model][dataset][i], component) for i in indices])
    return np.max(np.stack(model_scores, axis=1), axis=1)


def evaluate():
    original = {model: c2i.pack("real", model) for model in c2i.MODELS}
    packed = {model: {dataset: pack(dataset, model) for dataset in DATASETS} for model in c2i.MODELS}
    results = {"config": {
        "seeds": SEEDS, "methods": METHODS, "banks_excluding_target_family": BANKS,
        "counts": COUNTS, "external_calibration": 500, "external_test_real": 500,
        "external_test_fake_per_generator": 300, "aggregation": "max",
        "protocol": "Q-only real-reference residual; original DARG real fit; disjoint external calibration/test; target-family bank exclusion",
        "motivation": "P0 Q-only nearly matches LQc; Q/R extraction needs no class or text conditioning",
        "note": "three splits quantify calibration variability on one external dataset, not three independent datasets",
        "example": True, "example_scope": "1000 independent real and 300 fake per target from local 6000-image pools",
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, _, _, _, _, _ = c2i.fixed_test_split(seed)
        residualizers = {}
        for model in c2i.MODELS:
            reference = [original[model][i] for i in ref_idx]
            selection = [original[model][i] for i in select_idx]
            residualizers[model] = {
                method: ConditionalResidualizer({"raw_r": "raw_r", "residual_q": "q"}[method]).fit(
                    reference, selection) for method in METHODS}
        external_perm = np.random.RandomState(7000 + seed).permutation(COUNTS["ImageNet_real"])
        cal_idx, test_idx = external_perm[:500], external_perm[500:]
        fake_idx = np.arange(300)
        seed_result = {"bank_excluded": {}, "full_reference_bank": {}}
        for bank_mode in ("bank_excluded", "full_reference_bank"):
            for target in TARGETS:
                bank = BANKS[target] if bank_mode == "bank_excluded" else tuple(c2i.MODELS)
                target_result = {}
                for method in METHODS:
                    cal = bank_score(residualizers, bank, packed, "ImageNet_real", cal_idx, method)
                    real = bank_score(residualizers, bank, packed, "ImageNet_real", test_idx, method)
                    fake = bank_score(residualizers, bank, packed, target, fake_idx, method)
                    tau = conformal_tau(cal)
                    y = np.array([0] * len(real) + [1] * len(fake))
                    scores = np.concatenate([real, fake])
                    target_result[method] = metric(y, scores, len(real), tau)
                    fp = int((real > tau).sum())
                    fn = int((fake <= tau).sum())
                    target_result[method].update({
                        "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                    })
                    np.savez(os.path.join(OUT, f"scores_{bank_mode}_{target}_{method}_seed{seed}.npz"),
                             y=y, test=scores, cal=cal, threshold=tau, models=np.array(bank),
                             external_cal_idx=cal_idx, external_test_idx=test_idx)
                seed_result[bank_mode][target] = target_result
                print(f"seed={seed} {bank_mode} target={target} " + "; ".join(
                    f"{method}={target_result[method]['AUROC']:.4f}" for method in METHODS), flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "dart_cycle_external_p3_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "dart_cycle_external_p3.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def summarize(results):
    summary = {}
    for bank_mode in ("bank_excluded", "full_reference_bank"):
        bank_summary = {}
        for method in METHODS:
            macro, fprs, uppers, tpr1, tpr5, operating_tpr = [], [], [], [], [], []
            per_target = {target: [] for target in TARGETS}
            for seed in SEEDS:
                entries = [results["seeds"][str(seed)][bank_mode][target][method] for target in TARGETS]
                macro.append(float(np.mean([x["AUROC"] for x in entries])))
                for target, entry in zip(TARGETS, entries):
                    per_target[target].append(entry["AUROC"])
                fprs.extend(x["FPR"] for x in entries)
                uppers.extend(x["FPR_one_sided_95_upper"] for x in entries)
                tpr1.extend(x["TPR@1%FPR"] for x in entries)
                tpr5.extend(x["TPR@5%FPR"] for x in entries)
                operating_tpr.extend(x["TPR_at_external_threshold"] for x in entries)
            bank_summary[method] = {
                "macro_AUROC_per_seed": macro, "mean": float(np.mean(macro)),
                "std": float(np.std(macro, ddof=1)),
                "per_target_mean_AUROC": {target: float(np.mean(values)) for target, values in per_target.items()},
                "FPR_range": [min(fprs), max(fprs)], "worst_FPR_one_sided_95_upper": max(uppers),
                "TPR@1%FPR": float(np.mean(tpr1)), "TPR@5%FPR": float(np.mean(tpr5)),
                "TPR_at_external_threshold": float(np.mean(operating_tpr)),
            }
        summary[bank_mode] = bank_summary
    return summary


def main():
    os.makedirs(FEATURE_DIR, exist_ok=True)
    stage = os.environ.get("DART_P3_STAGE", "evaluate")
    if stage == "prepare":
        prepare()
    elif stage == "features":
        models = tuple(os.environ.get("DART_P3_MODELS", ",".join(c2i.MODELS)).split(","))
        for model in models:
            extract_model(model)
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
