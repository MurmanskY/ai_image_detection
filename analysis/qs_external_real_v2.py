"""QS-ACDD 在 ImageNetV2 独立真实来源上的原校准与再校准验证。"""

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
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import dart_external_real_p0 as external_real  # noqa: E402
from analysis import qs_codec_robustness as transform  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

BANK = tuple(os.environ.get("QS_V2_BANK", ",".join(protocol.UNKNOWN_BANK)).split(","))
if not BANK or any(model not in protocol.UNKNOWN_BANK for model in BANK):
    raise ValueError(f"invalid V2 bank: {BANK}")
BASE_OUT = os.path.join(PROJ, "outputs", "qs_external_real_v2")
OUT = BASE_OUT if BANK == protocol.UNKNOWN_BANK else os.path.join(
    PROJ, "outputs", "qs_external_real_v2_" + "__".join(BANK))
CLIP_PATH = os.path.join(BASE_OUT, "clip_v2.npz")
N_EXTERNAL = 300


def score_path(method, calibration, seed):
    return os.path.join(OUT, f"scores_{method}_{calibration}_seed{seed}.npz")


def stack(arrays, name, indices):
    return acdd.stack_provenance(arrays, name, indices, bank=BANK)


@torch.inference_mode()
def extract_clip():
    os.makedirs(OUT, exist_ok=True)
    if os.path.exists(CLIP_PATH):
        return
    external_real.prepare_subset()
    dataset = ImageFolder(external_real.SUBSET, allow_empty=True)
    paths = [sample[0] for sample in dataset.samples]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    from torchvision import transforms as T
    image_transform = T.Compose([
        T.Resize(224), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD),
    ])
    loader = DataLoader(univfd.Images(paths, image_transform), batch_size=64,
                        num_workers=4, pin_memory=True)
    values = []
    for images in loader:
        values.append(backbone(images.to(device)).float().cpu().numpy())
    features = np.concatenate(values)
    assert features.shape == (N_EXTERNAL, 768) and np.isfinite(features).all()
    np.savez(CLIP_PATH, features=features)


def summarize(results):
    output = {}
    for calibration in ("original", "v2"):
        for method in ("semantic", "quantile"):
            entries = [results["seeds"][str(seed)][calibration][method]
                       for seed in protocol.SEEDS]
            aucs = [entry["AUROC"] for entry in entries]
            output[f"{calibration}::{method}"] = {
                "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
                "std": float(np.std(aucs, ddof=1)),
                "FPR_range": [min(entry["FPR"] for entry in entries),
                              max(entry["FPR"] for entry in entries)],
                "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
                "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
            }
    return output


def paired_tests(results):
    output = {}
    for calibration in ("original", "v2"):
        rows = {}
        for seed in protocol.SEEDS:
            candidate = np.load(score_path("quantile", calibration, seed))
            baseline = np.load(score_path("semantic", calibration, seed))
            delta, interval = paired_boot_macro_fast(
                {"v2": (candidate["y"], candidate["test"], baseline["test"])},
                n_boot=2000, seed=161000 + seed)
            rows[str(seed)] = {"quantile_minus_semantic": delta, "CI95": interval}
        output[calibration] = rows
    return output


def evaluate():
    clip = np.load(univfd.FEATURES)
    v2_clip = torch.tensor(np.load(CLIP_PATH)["features"], dtype=torch.float32)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in BANK}
    v2_packed = {model: external_real.pack(model) for model in BANK}
    darg_packed = {generator: {model: protocol.c2i.pack(generator, model) for model in BANK}
                   for generator in univfd.TRAIN_GENS}
    results = {"config": {
        "seeds": protocol.SEEDS, "bank": BANK,
        "external_real": "ImageNetV2 matched-frequency subset300",
        "external_real_count": 300, "fake_test": 1000,
        "v2_calibration_test": [150, 150],
        "protocol": "original ARF reference/selection/training; original calibration vs disjoint V2 recalibration; LlamaGen strict-unknown fake",
        "example": True,
    }, "seeds": {}}
    for seed in protocol.SEEDS:
        ref_idx, select_idx, original_cal_idx, _ = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance = dict(np.load(acdd.provenance_path(seed)))
        semantic_train_x = [clip["arf_val_real"][ref_idx]]
        semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
        prov_train = [stack(provenance, "arf_val_real", ref_idx)]
        semantic_val_x = [clip["arf_val_real"][select_idx]]
        semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
        prov_val = [stack(provenance, "arf_val_real", select_idx)]
        for generator in univfd.TRAIN_GENS:
            semantic_train_x.append(clip[generator][train_idx])
            semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
            prov_train.append(stack(provenance, generator, train_idx))
            semantic_val_x.append(clip[generator][val_idx])
            semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
            prov_val.append(stack(provenance, generator, val_idx))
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
        residualizers = acdd.fit_residualizers(real_packed, ref_idx, select_idx, bank=BANK)
        center, scale = {}, {}
        for model in BANK:
            values = np.stack([acdd.model_values(residualizers[model], image)
                               for image in real_packed[model]])
            center[model] = values[ref_idx].mean(axis=0)
            scale[model] = values[ref_idx].std(axis=0) + 1e-6
        v2_prov = transform.transform_provenance(
            residualizers, {"v2_real": v2_packed}, center, scale, bank=BANK)
        v2_prov = torch.tensor(stack(v2_prov, "v2_real", np.arange(N_EXTERNAL)))
        real_tensor = torch.tensor(clip["arf_val_real"], dtype=torch.float32)
        fake_tensor = torch.tensor(clip["arf_val_fake"], dtype=torch.float32)
        real_prov = torch.tensor(stack(provenance, "arf_val_real", np.arange(protocol.N_REAL)))
        fake_prov = torch.tensor(stack(provenance, "arf_val_fake", np.arange(protocol.N_FAKE)))
        anchor_scale = acdd.validation_logit(
            semantic_head, None, semantic_val_x[:protocol.N_SELECT], prov_val[:protocol.N_SELECT]).std().item()
        permutation = np.random.RandomState(11000 + seed).permutation(N_EXTERNAL)
        v2_cal_idx, v2_test_idx = permutation[:150], permutation[150:]
        seed_result = {"baseline_val_AP": baseline_ap}
        for calibration in ("original", "v2"):
            if calibration == "original":
                cal_tensor, cal_prov = real_tensor, real_prov
                cal_idx, test_idx = original_cal_idx, np.arange(N_EXTERNAL)
            else:
                cal_tensor, cal_prov = v2_clip, v2_prov
                cal_idx, test_idx = v2_cal_idx, v2_test_idx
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
                v2_raw = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, v2_clip, v2_prov, correction_scale)
                v2_semantic = acdd.validation_logit(semantic_head, None, v2_clip, v2_prov)
                correction = (v2_raw - v2_semantic)[test_idx]
                tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                real = v2_raw.sigmoid().numpy()[test_idx]
                fake = acdd.validation_logit_scaled(
                    semantic_head, active_adapter, fake_tensor, fake_prov,
                    correction_scale).sigmoid().numpy()
                cal = cal_all[cal_idx]
                threshold = conformal_tau(cal)
                y = np.array([0] * len(real) + [1] * len(fake))
                scores = np.concatenate([real, fake])
                result = protocol.metric(y, scores, len(real), threshold)
                fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
                result.update({
                    "FPR_one_sided_95_upper": protocol.wilson_interval(
                        fp, len(real), z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
                    "diagnostics": {**info, "correction_scale": correction_scale,
                                    "correction_ratio": ratio, "disagreement_bound": bound,
                                    "real_test_correction_tail": tail},
                })
                seed_result.setdefault(calibration, {})[method] = result
                np.savez(score_path(method, calibration, seed), y=y, test=scores, cal=cal,
                         threshold=threshold, external_cal_idx=cal_idx, external_test_idx=test_idx,
                         calibration_source=calibration)
                print(f"v2 seed={seed} {calibration} {method} AUROC={result['AUROC']:.4f} FPR={result['FPR']:.4f}", flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "qs_external_real_v2_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests(results)
    with open(os.path.join(OUT, "qs_external_real_v2.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("QS_V2_STAGE", "evaluate")
    if stage == "features":
        extract_clip()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
