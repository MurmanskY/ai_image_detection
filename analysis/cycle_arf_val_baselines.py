"""同一 ARF validation 上的 D3QE 与 Data Provenance 原始 encoder 对照。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import dart_cycle_external_p3 as gpu_protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "cycle_arf_val_baselines")
D3QE_OUT = os.path.join(OUT, "d3qe_scores.npz")
DP_OUT = os.path.join(OUT, "data_provenance_original_scores.npz")
DP_METHODS = ("dp_reconstruction", "dp_quant_loss", "dp_enc_loss",
              "dp_enc_loss_uncalibrated", "dp_combined")
METHODS = ("d3qe",) + DP_METHODS


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def acquire_gpu():
    if "DART_BASELINE_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_BASELINE_GPU"]
        gpu_protocol.acquire_gpu()
    else:
        protocol.c2i.acquire_gpu()


def score_path(method, seed):
    return os.path.join(OUT, f"scores_{method}_seed{seed}.npz")


@torch.inference_mode()
def extract_d3qe():
    acquire_gpu()
    sys.path.insert(0, os.path.join(PROJ, "third_party", "D3QE"))
    from networks.D3QE import D3QE

    device = torch.device("cuda:0")
    model = D3QE(os.path.join(PROJ, "pretrained", "vq_ds16_c2i.pt"))
    checkpoint = torch.load(os.path.join(
        PROJ, "third_party", "D3QE", "pretrained", "model_epoch_best.pth"),
        map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval().to(device)
    transform = T.Compose([
        T.Resize(256), T.CenterCrop(256), T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    paths, _ = protocol.source_data()
    output = {}
    for dataset in protocol.DATASETS:
        loader = DataLoader(Images(paths[dataset], transform), batch_size=16,
                            num_workers=4, pin_memory=True)
        scores = []
        for images in loader:
            scores.append(model(images.to(device)).sigmoid().flatten().cpu().numpy())
        output[dataset] = np.concatenate(scores)
        print(f"D3QE {dataset}: {len(output[dataset])}", flush=True)
    np.savez(D3QE_OUT, **output)
    del model
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def extract_data_provenance():
    acquire_gpu()
    sys.path.insert(0, os.path.join(PROJ, "third_party", "DataProvenanceIAR"))
    from dataprov import build_model
    from dataprov.config import load_config
    from dataprov import signals

    device = torch.device("cuda:0")
    cfg = load_config("llamagen", [
        "load_generator=false",
        f"vq_path={os.path.join(PROJ, 'pretrained', 'vq_ds16_c2i.pt')}",
    ])
    model = build_model("llamagen", cfg, device=device)
    model.eval()
    paths, _ = protocol.source_data()
    output = {}
    for dataset in protocol.DATASETS:
        loader = DataLoader(Images(paths[dataset], model.image_transform()), batch_size=8,
                            num_workers=4, pin_memory=True)
        values = {}
        for images in loader:
            native = model.to_model_range(images.to(device))
            scores = signals.provenance_signals(model, native)
            for key, value in scores.items():
                values.setdefault(key, []).append(value)
        for key, value in values.items():
            output[f"{key}::{dataset}"] = -np.concatenate(value)
        print(f"Data Provenance original {dataset}: {len(paths[dataset])}", flush=True)
    np.savez(DP_OUT, **output)
    del model
    gc.collect()
    torch.cuda.empty_cache()


def evaluate():
    results = {"config": {
        "seeds": protocol.SEEDS, "calibration": protocol.N_CAL,
        "test_real": protocol.N_TEST_REAL, "test_fake": protocol.N_FAKE,
        "d3qe": "official model_epoch_best; supervised on ARF LlamaGen; same external images",
        "data_provenance": "LlamaGen ORIGINAL encoder; negative signals so higher means fake; target-reference available",
        "note": "D3QE and target provenance are not strict unknown-family methods; no cross-setting rank claim",
        "example": True,
    }, "seeds": {}}
    d3qe = np.load(D3QE_OUT) if os.path.exists(D3QE_OUT) else None
    dp = np.load(DP_OUT) if os.path.exists(DP_OUT) else None
    for seed in protocol.SEEDS:
        _, _, cal_idx, test_idx = protocol.external_split(seed)
        fake_idx = np.arange(protocol.N_FAKE)
        seed_result = {}
        for method in METHODS:
            if method == "d3qe":
                if d3qe is None:
                    continue
                real_all, fake_all = d3qe["arf_val_real"], d3qe["arf_val_fake"]
            else:
                if dp is None:
                    continue
                key = method[len("dp_"):]
                real_all, fake_all = dp[f"{key}::arf_val_real"], dp[f"{key}::arf_val_fake"]
            cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all[fake_idx]
            tau = conformal_tau(cal)
            y = np.array([0] * len(real) + [1] * len(fake))
            scores = np.concatenate([real, fake])
            seed_result[method] = metric(y, scores, len(real), tau)
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            seed_result[method].update({
                "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
            })
            np.savez(score_path(method, seed), y=y, test=scores, cal=cal, threshold=tau,
                     external_cal_idx=cal_idx, external_test_idx=test_idx)
        results["seeds"][str(seed)] = seed_result
        print(f"baseline seed={seed} complete", flush=True)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "cycle_arf_val_baselines.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def summarize(results):
    summary = {}
    for method in METHODS:
        if method not in results["seeds"]["0"]:
            continue
        aucs, fprs, uppers = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        for seed in protocol.SEEDS:
            entry = results["seeds"][str(seed)][method]
            aucs.append(entry["AUROC"])
            fprs.append(entry["FPR"])
            uppers.append(entry["FPR_one_sided_95_upper"])
            for level in tprs:
                tprs[level].append(entry[f"TPR@{level}%FPR"])
        summary[method] = {
            "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs, ddof=1)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_one_sided_95_upper": max(uppers),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    return summary


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("DART_BASELINE_STAGE", "evaluate")
    if stage == "d3qe":
        extract_d3qe()
    elif stage == "dataprov":
        extract_data_provenance()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
