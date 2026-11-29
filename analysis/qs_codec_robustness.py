"""QS-ACDD 的 JPEG codec 鲁棒性与独立再校准验证。"""

import json
import os
import sys

import numpy as np
import torch
from PIL import Image

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_p0 import scale_tensor  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_codec_robustness")
CODECS = (95, 85, 75, 50)
N_REAL, N_FAKE = 1000, 300


def codec_root(quality):
    return os.path.join(PROJ, "data", "ARForensics", "val_codec", f"jpeg{quality}")


def prepare():
    manifest = protocol.prepare()
    for quality in CODECS:
        root = codec_root(quality)
        os.makedirs(root, exist_ok=True)
        manifest_path = os.path.join(root, "manifest.json")
        if os.path.exists(manifest_path):
            saved = json.load(open(manifest_path))
            paths = [row["path"] for dataset in saved.values() for row in dataset]
            if len(paths) == N_REAL + N_FAKE and len(set(paths)) == len(paths) \
                    and all("source_path" in row for dataset in saved.values() for row in dataset):
                continue
        output = {"arf_val_real": [], "arf_val_fake": []}
        for dataset, count in (("arf_val_real", N_REAL), ("arf_val_fake", N_FAKE)):
            for index, row in enumerate(manifest[dataset][:count]):
                source = os.path.join(PROJ, row["path"])
                prefix = "" if dataset == "arf_val_real" else "fake_"
                basename = f"{prefix}{index:05d}.jpg"
                target = os.path.join(root, basename)
                if not os.path.exists(target):
                    with Image.open(source) as image:
                        image.convert("RGB").save(target, "JPEG", quality=quality)
                output[dataset].append({"path": os.path.relpath(target, PROJ),
                                        "source_path": row["path"], "condition": row["condition"]})
        with open(manifest_path, "w") as f:
            json.dump(output, f, indent=2)


@torch.inference_mode()
def extract_models(quality):
    manifest = json.load(open(os.path.join(codec_root(quality), "manifest.json")))
    original_source_data = protocol.source_data
    original_feature_dir = protocol.FEATURE_DIR
    protocol.FEATURE_DIR = os.path.join(OUT, f"jpeg{quality}")
    os.makedirs(protocol.FEATURE_DIR, exist_ok=True)
    protocol.source_data = lambda: (
        {name: [os.path.join(PROJ, row["path"]) for row in manifest[name]] for name in protocol.DATASETS},
        {name: np.asarray([row["condition"] for row in manifest[name]]) for name in protocol.DATASETS})
    protocol.COUNTS.update({"arf_val_real": N_REAL, "arf_val_fake": N_FAKE})
    os.environ["DART_VAL_DATASETS"] = ",".join(protocol.DATASETS)
    try:
        for model in protocol.c2i.MODELS:
            protocol.extract_model(model)
    finally:
        protocol.source_data = original_source_data
        protocol.FEATURE_DIR = original_feature_dir
        protocol.COUNTS.update({"arf_val_real": protocol.N_REAL, "arf_val_fake": 1000})
    clip_path = os.path.join(OUT, f"clip_jpeg{quality}.npz")
    if not os.path.exists(clip_path):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        backbone, _ = build_backbone("clip_vit_l14")
        backbone.eval().to(device)
        from torch.utils.data import DataLoader
        from torchvision import transforms as T
        transform = T.Compose([
            T.Resize(224), T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD),
        ])
        output = {}
        for dataset in protocol.DATASETS:
            paths = [os.path.join(PROJ, row["path"]) for row in manifest[dataset]]
            loader = DataLoader(univfd.Images(paths, transform), batch_size=64,
                                num_workers=4, pin_memory=True)
            values = []
            for images in loader:
                values.append(backbone(images.to(device)).float().cpu().numpy())
            output[dataset] = np.concatenate(values)
        np.savez(clip_path, **output)


def pack(quality, dataset, model):
    path = os.path.join(OUT, f"jpeg{quality}", f"dataset={dataset}_model={model}.pt")
    features = torch.load(path, map_location="cpu", weights_only=False)
    diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()
    lengths = features.get("scale_lengths") or [diff.shape[1]]
    quant = features["quant_err"].float().numpy()
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    return scale_tensor(diff, lengths, quant, features["rec_err"].float().numpy())


def fit_original_residualizers(real_packed, ref_idx, select_idx):
    output = {}
    for model in protocol.UNKNOWN_BANK:
        reference = [real_packed[model][i] for i in ref_idx]
        selection = [real_packed[model][i] for i in select_idx]
        output[model] = {
            "q": acdd.ConditionalResidualizer("q").fit(reference, selection),
            "lq": acdd.ConditionalResidualizer("lq").fit(reference, selection),
        }
    return output


def transform_provenance(residualizers, packed, center, scale, bank=None):
    arrays = {}
    bank = protocol.UNKNOWN_BANK if bank is None else tuple(bank)
    for name, model_images in packed.items():
        for model in bank:
            values = np.stack([acdd.model_values(residualizers[model], image)
                               for image in model_images[model]])
            arrays[f"{model}::{name}"] = (values - center[model]) / scale[model]
    return arrays


def summarize(results):
    summary = {}
    for quality in ("original",) + CODECS:
        calibrations = ("original",) if quality == "original" else ("original", "codec")
        label = quality if quality == "original" else f"jpeg{quality}"
        for method in ("semantic", "quantile"):
            for calibration in calibrations:
                aucs, fprs, uppers = [], [], []
                tprs = {level: [] for level in ("0.1", "1", "5")}
                for seed in protocol.SEEDS:
                    entry = results["codecs"][str(quality)][method][calibration][str(seed)]
                    aucs.append(entry["AUROC"])
                    fprs.append(entry["FPR"])
                    uppers.append(entry["FPR_one_sided_95_upper"])
                    for level in tprs:
                        tprs[level].append(entry[f"TPR@{level}%FPR"])
                summary[f"{label}::{method}::{calibration}"] = {
                    "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                    "std": float(np.std(aucs, ddof=1)), "FPR_range": [min(fprs), max(fprs)],
                    "worst_FPR_one_sided_95_upper": max(uppers),
                    **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
                }
    return summary


def evaluate():
    original_manifest = protocol.prepare()
    real_packed = {model: protocol.pack("arf_val_real", model) for model in protocol.UNKNOWN_BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in protocol.UNKNOWN_BANK}
    darg_packed = {
        generator: {model: protocol.c2i.pack(generator, model) for model in protocol.UNKNOWN_BANK}
        for generator in univfd.TRAIN_GENS
    }
    original_clip = np.load(univfd.FEATURES)
    results = {"config": {
        "seeds": protocol.SEEDS, "codecs": CODECS, "real": N_REAL, "fake": N_FAKE,
        "protocol": "original real reference/selection and fake training; compressed test; original vs codec-specific independent calibration",
        "example": True,
    }, "codecs": {}}
    for seed in protocol.SEEDS:
        ref_idx, select_idx, _, _ = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance = dict(np.load(acdd.provenance_path(seed))) if os.path.exists(acdd.provenance_path(seed)) \
            else acdd.build_provenance(seed, real_packed, fake_packed, darg_packed)[0]
        semantic_train_x = [original_clip["arf_val_real"][ref_idx]]
        semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
        prov_train = [acdd.stack_provenance(provenance, "arf_val_real", ref_idx)]
        semantic_val_x = [original_clip["arf_val_real"][select_idx]]
        semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
        prov_val = [acdd.stack_provenance(provenance, "arf_val_real", select_idx)]
        for generator in univfd.TRAIN_GENS:
            semantic_train_x.append(original_clip[generator][train_idx])
            semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
            prov_train.append(acdd.stack_provenance(provenance, generator, train_idx))
            semantic_val_x.append(original_clip[generator][val_idx])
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
        residualizers = fit_original_residualizers(real_packed, ref_idx, select_idx)
        center, scale = {}, {}
        for model in protocol.UNKNOWN_BANK:
            values = np.stack([acdd.model_values(residualizers[model], image)
                               for image in real_packed[model]])
            center[model] = values[ref_idx].mean(axis=0)
            scale[model] = values[ref_idx].std(axis=0) + 1e-6
        for quality in ("original",) + CODECS:
            label = quality if quality == "original" else f"jpeg{quality}"
            if quality == "original":
                codec_prov, codec_clip = provenance, original_clip
            else:
                real_packed_codec = {model: pack(quality, "arf_val_real", model) for model in protocol.UNKNOWN_BANK}
                fake_packed_codec = {model: pack(quality, "arf_val_fake", model) for model in protocol.UNKNOWN_BANK}
                codec_prov = transform_provenance(residualizers, {
                    "arf_val_real": real_packed_codec,
                    "arf_val_fake": fake_packed_codec}, center, scale)
                codec_clip = np.load(os.path.join(OUT, f"clip_jpeg{quality}.npz"))
            real_prov = acdd.stack_provenance(codec_prov, "arf_val_real", np.arange(N_REAL))
            fake_prov = acdd.stack_provenance(codec_prov, "arf_val_fake", np.arange(N_FAKE))
            real_tensor = torch.tensor(codec_clip["arf_val_real"][:N_REAL], dtype=torch.float32)
            fake_tensor = torch.tensor(codec_clip["arf_val_fake"][:N_FAKE], dtype=torch.float32)
            permutation = np.random.RandomState(9000 + seed).permutation(N_REAL)
            cal_idx, test_idx = permutation[:500], permutation[500:]
            anchor_scale = acdd.validation_logit(
                semantic_head, None, semantic_val_x[:protocol.N_SELECT],
                prov_val[:protocol.N_SELECT]).std().item()
            calibrations = ("original",) if quality == "original" else ("original", "codec")
            for calibration in calibrations:
                if calibration == "original":
                    cal_tensor = torch.tensor(original_clip["arf_val_real"][:N_REAL], dtype=torch.float32)
                    cal_prov = acdd.stack_provenance(provenance, "arf_val_real", np.arange(N_REAL))
                else:
                    cal_tensor, cal_prov = real_tensor, real_prov
                for method in ("semantic", "quantile"):
                    active_adapter = None if method == "semantic" else adapter
                    if active_adapter is None:
                        correction_scale, ratio, bound = 0.0, 0.0, 0.0
                    else:
                        correction_scale, ratio, bound = acdd.quantile_calibration_scale(
                            semantic_head, active_adapter, cal_tensor[cal_idx], cal_prov[cal_idx],
                            anchor_scale=anchor_scale)
                    cal_all = acdd.validation_logit_scaled(
                        semantic_head, active_adapter, cal_tensor, cal_prov, correction_scale).sigmoid().numpy()
                    adapted_raw = acdd.validation_logit_scaled(
                        semantic_head, active_adapter, real_tensor, real_prov, correction_scale)
                    semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
                    correction = (adapted_raw - semantic_raw)[test_idx]
                    tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                    real_all = adapted_raw.sigmoid().numpy()
                    fake_all = acdd.validation_logit_scaled(
                        semantic_head, active_adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
                    cal, real, fake = cal_all[cal_idx], real_all[test_idx], fake_all
                    tau = conformal_tau(cal)
                    y = np.array([0] * len(real) + [1] * len(fake))
                    scores = np.concatenate([real, fake])
                    result = protocol.metric(y, scores, len(real), tau)
                    fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                    result.update({
                        "FPR_one_sided_95_upper": protocol.wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                        "diagnostics": {"correction_scale": correction_scale, "correction_ratio": ratio,
                                        "disagreement_bound": bound, "real_test_correction_tail": tail},
                    })
                    results["codecs"].setdefault(str(quality), {}).setdefault(method, {}).setdefault(
                        calibration, {})[str(seed)] = result
                    np.savez(os.path.join(OUT, f"scores_{label}_{method}_{calibration}_seed{seed}.npz"),
                             y=y, test=scores, cal=cal, threshold=tau,
                             external_cal_idx=cal_idx, external_test_idx=test_idx)
                    print(f"seed={seed} {label} {method} {calibration} AUROC={result['AUROC']:.4f}", flush=True)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "qs_codec_robustness.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    stage = os.environ.get("DART_CODEC_STAGE", "evaluate")
    if stage == "prepare":
        prepare()
    elif stage == "features":
        qualities = tuple(int(value) for value in os.environ.get(
            "DART_CODEC_QUALITIES", ",".join(map(str, CODECS))).split(","))
        if any(quality not in CODECS for quality in qualities):
            raise ValueError(f"unknown codec selection: {qualities}")
        for quality in qualities:
            extract_models(quality)
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
