"""将 ARF validation real 扩到 10000，并评估 5000/5000 calibration/test。"""

import json
import os
import re
import sys
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_p0 import scale_tensor  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "cycle_arf_val_expanded")
EXTRA_DIR = os.path.join(OUT, "features")
CLIP_PATH = os.path.join(OUT, "clip_extra.npz")
N_EXTRA = 4000


def prepare():
    os.makedirs(EXTRA_DIR, exist_ok=True)
    path = os.path.join(OUT, "extra_manifest.json")
    if os.path.exists(path):
        return json.load(open(path))
    existing = protocol.prepare()
    used = {row["zip_entry"] for row in existing["arf_val_real"]}
    candidates = []
    with zipfile.ZipFile(protocol.ZIP) as archive:
        for name in sorted(archive.namelist()):
            if "/0_real/" in name and name.lower().endswith((".jpg", ".jpeg", ".png")) and name not in used:
                candidates.append(name)
        rng = np.random.RandomState(20261130)
        indices = np.sort(rng.choice(len(candidates), N_EXTRA, replace=False))
        labels = protocol.val_labels()
        destination = os.path.join(protocol.DATA_ROOT, "expanded_real")
        os.makedirs(destination, exist_ok=True)
        manifest = []
        for index in indices:
            entry = candidates[index]
            basename = os.path.basename(entry)
            target = os.path.join(destination, basename)
            if not os.path.exists(target):
                with archive.open(entry) as src, open(target, "wb") as dst:
                    dst.write(src.read())
            image_id = int(re.search(r"ILSVRC2012_val_(\d+)", basename).group(1))
            manifest.append({"path": os.path.relpath(target, PROJ),
                             "condition": labels[image_id], "zip_entry": entry})
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


@torch.inference_mode()
def extract_clip(paths):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    from torchvision import transforms as T
    transform = T.Compose([
        T.Resize(224), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD),
    ])
    loader = DataLoader(univfd.Images(paths, transform), batch_size=64,
                        num_workers=4, pin_memory=True)
    values = []
    for images in loader:
        values.append(backbone(images.to(device)).float().cpu().numpy())
    np.savez(CLIP_PATH, features=np.concatenate(values))


def extract_models():
    manifest = prepare()
    paths = [os.path.join(PROJ, row["path"]) for row in manifest]
    conditions = np.asarray([row["condition"] for row in manifest])
    original_source_data = protocol.source_data
    original_feature_dir = protocol.FEATURE_DIR
    protocol.source_data = lambda: ({"arf_val_real": paths}, {"arf_val_real": conditions})
    protocol.COUNTS["arf_val_real"] = len(paths)
    protocol.FEATURE_DIR = EXTRA_DIR
    os.environ["DART_VAL_DATASETS"] = "arf_val_real"
    models = tuple(os.environ.get("DART_VAL_MODELS", ",".join(protocol.c2i.MODELS)).split(","))
    try:
        for model in models:
            protocol.extract_model(model)
    finally:
        protocol.source_data = original_source_data
        protocol.FEATURE_DIR = original_feature_dir
        protocol.COUNTS["arf_val_real"] = protocol.N_REAL
    if not os.path.exists(CLIP_PATH):
        extract_clip(paths)


def pack_extra(model):
    path = os.path.join(EXTRA_DIR, f"dataset=arf_val_real_model={model}.pt")
    features = torch.load(path, map_location="cpu", weights_only=False)
    diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()
    lengths = features.get("scale_lengths") or [diff.shape[1]]
    quant = features["quant_err"].float().numpy()
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    return scale_tensor(diff, lengths, quant, features["rec_err"].float().numpy())


def summarize(results):
    summary = {}
    for method in ("semantic", "quantile"):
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


def evaluate():
    clip_data = np.load(univfd.FEATURES)
    clip = np.concatenate([clip_data["arf_val_real"],
                           np.load(CLIP_PATH)["features"]], axis=0)
    fake_clip = clip_data["arf_val_fake"]
    real_packed = {model: protocol.pack("arf_val_real", model) + pack_extra(model)
                   for model in protocol.UNKNOWN_BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in protocol.UNKNOWN_BANK}
    darg_packed = {
        generator: {model: protocol.c2i.pack(generator, model) for model in protocol.UNKNOWN_BANK}
        for generator in univfd.TRAIN_GENS
    }
    results = {"config": {
        "seeds": protocol.SEEDS, "real": 10000, "calibration": 5000, "test_real": 5000,
        "test_fake": 1000, "protocol": "original reference/selection; independent 5000/5000 calibration/test; same adapter and quantile shrinkage",
        "example": True,
    }, "seeds": {}}
    for seed in protocol.SEEDS:
        ref_idx, select_idx, _, _ = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance_cache = os.path.join(OUT, f"provenance_seed{seed}.npz")
        provenance = dict(np.load(provenance_cache)) if os.path.exists(provenance_cache) \
            else acdd.build_provenance(seed, real_packed, fake_packed, darg_packed,
                                       cache_path=provenance_cache)[0]
        semantic_train_x = [clip[ref_idx]]
        semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
        prov_train = [acdd.stack_provenance(provenance, "arf_val_real", ref_idx)]
        semantic_val_x = [clip[select_idx]]
        semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
        prov_val = [acdd.stack_provenance(provenance, "arf_val_real", select_idx)]
        for generator in univfd.TRAIN_GENS:
            semantic_train_x.append(clip_data[generator][train_idx])
            semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
            prov_train.append(acdd.stack_provenance(provenance, generator, train_idx))
            semantic_val_x.append(clip_data[generator][val_idx])
            semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
            prov_val.append(acdd.stack_provenance(provenance, generator, val_idx))
        semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
        semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
        prov_train = torch.tensor(np.concatenate(prov_train), dtype=torch.float32)
        semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
        semantic_val_y = np.concatenate(semantic_val_y)
        prov_val = torch.tensor(np.concatenate(prov_val), dtype=torch.float32)
        torch.manual_seed(seed)
        semantic_head, baseline_ap = univfd.train_linear(
            semantic_train_x.numpy(), semantic_train_y.numpy(),
            (semantic_val_x.numpy(), semantic_val_y), seed)
        adapter, info = acdd.train_adapter(
            semantic_head, semantic_train_x, prov_train, semantic_train_y,
            semantic_val_x, prov_val, semantic_val_y, seed, True)
        real_tensor = torch.tensor(clip, dtype=torch.float32)
        fake_tensor = torch.tensor(fake_clip, dtype=torch.float32)
        real_prov = acdd.stack_provenance(provenance, "arf_val_real", np.arange(10000))
        fake_prov = acdd.stack_provenance(provenance, "arf_val_fake", np.arange(1000))
        anchor_scale = acdd.validation_logit(
            semantic_head, None, semantic_val_x[:protocol.N_SELECT],
            prov_val[:protocol.N_SELECT]).std().item()
        permutation = np.random.RandomState(9000 + seed).permutation(10000)
        cal_idx, test_idx = permutation[:5000], permutation[5000:]
        for method in ("semantic", "quantile"):
            active_adapter = None if method == "semantic" else adapter
            if active_adapter is None:
                correction_scale, ratio, bound = 0.0, 0.0, 0.0
            else:
                correction_scale, ratio, bound = acdd.quantile_calibration_scale(
                    semantic_head, active_adapter, real_tensor[cal_idx], real_prov[cal_idx],
                    anchor_scale=anchor_scale)
            adapted_raw = acdd.validation_logit_scaled(
                semantic_head, active_adapter, real_tensor, real_prov, correction_scale)
            semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
            correction = (adapted_raw - semantic_raw)[test_idx]
            tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
            real_all = adapted_raw.sigmoid().numpy()
            fake_all = acdd.validation_logit_scaled(
                semantic_head, active_adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
            cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
            tau = conformal_tau(cal)
            y = np.array([0] * len(real) + [1] * len(fake))
            scores = np.concatenate([real, fake])
            result = protocol.metric(y, scores, len(real), tau)
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            result.update({
                "FPR_one_sided_95_upper": protocol.wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                "diagnostics": {**info, "correction_scale": correction_scale,
                                "correction_ratio": ratio, "disagreement_bound": bound,
                                "real_test_correction_tail": tail},
            })
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"),
                     y=y, test=scores, cal=cal, threshold=tau,
                     external_cal_idx=cal_idx, external_test_idx=test_idx)
            results["seeds"][str(seed)] = {**results["seeds"].get(str(seed), {}),
                                           method: result, "baseline_val_AP": baseline_ap}
            with open(os.path.join(OUT, "cycle_arf_val_expanded_partial.json"), "w") as f:
                json.dump(results, f, indent=2)
            print(f"expanded seed={seed} {method} AUROC={result['AUROC']:.4f}", flush=True)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "cycle_arf_val_expanded.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    stage = os.environ.get("DART_EXPAND_STAGE", "evaluate")
    if stage == "prepare":
        print(len(prepare()), flush=True)
    elif stage == "features":
        extract_models()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
