"""SAFE-α 在未使用 ImageNetV2 大样本上的外部确认。"""

import json
import os
import sys
import tarfile

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms as T

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import dart_external_real_p0 as external_real  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis import qs_codec_robustness as transform  # noqa: E402
from analysis.safe_alpha import optimal_exponent  # noqa: E402
from analysis.safe_evidence import conformal_evalues, merge_evalues, upper_tail_pvalues  # noqa: E402
from models.backbones import build_backbone  # noqa: E402
from prada.metrics import aeroblade  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_alpha_v2_large")
ROOT = os.path.join(PROJ, "data", "imagenetv2", "safe_alpha2000")
BANK = ("var_d20",)
N = 2000
SEEDS = protocol.SEEDS


def prepare():
    manifest_path = os.path.join(ROOT, "manifest.json")
    if os.path.exists(manifest_path):
        manifest = json.load(open(manifest_path))
        if len(manifest) == N:
            return manifest
    old = set(external_real.selected_members(n=300))
    candidates = sorted(set(external_real.selected_members(n=2500)) - old)
    selected = np.random.RandomState(20261204).choice(candidates, N, replace=False).tolist()
    selected_set = set(selected)
    os.makedirs(ROOT, exist_ok=True)
    manifest = []
    with tarfile.open(external_real.TAR) as archive:
        for member in archive.getmembers():
            prefix, extension = member.name.rsplit(".", 1)
            if prefix not in selected_set or extension != "cls":
                continue
            label = int(archive.extractfile(member).read().strip())
            directory = os.path.join(ROOT, f"{label:03d}")
            os.makedirs(directory, exist_ok=True)
            path = os.path.join(directory, f"{prefix}.webp")
            if not os.path.exists(path):
                with open(path, "wb") as f:
                    f.write(archive.extractfile(f"{prefix}.webp").read())
            manifest.append({"prefix": prefix, "condition": label,
                             "path": os.path.relpath(path, PROJ)})
    order = {prefix: index for index, prefix in enumerate(selected)}
    manifest.sort(key=lambda row: order[row["prefix"]])
    assert len(manifest) == N and not {row["prefix"] for row in manifest} & old
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"prepared {N} unused ImageNetV2 images", flush=True)
    return manifest


def source_data():
    manifest = prepare()
    return ([os.path.join(PROJ, row["path"]) for row in manifest],
            np.asarray([row["condition"] for row in manifest], dtype=np.int64))


@torch.inference_mode()
def extract_ar():
    original_source_data = protocol.source_data
    original_feature_dir = protocol.FEATURE_DIR
    paths, conditions = source_data()
    protocol.FEATURE_DIR = os.path.join(OUT, "features")
    os.makedirs(protocol.FEATURE_DIR, exist_ok=True)
    protocol.source_data = lambda: ({"arf_val_real": paths}, {"arf_val_real": conditions})
    protocol.COUNTS["arf_val_real"] = N
    os.environ["DART_VAL_DATASETS"] = "arf_val_real"
    try:
        protocol.extract_model(BANK[0])
    finally:
        protocol.source_data = original_source_data
        protocol.FEATURE_DIR = original_feature_dir
        protocol.COUNTS["arf_val_real"] = protocol.N_REAL


@torch.inference_mode()
def extract_clip():
    path = os.path.join(OUT, "clip_v2.npz")
    if os.path.exists(path):
        return
    paths, _ = source_data()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    image_transform = T.Compose([T.Resize(224), T.CenterCrop(224), T.ToTensor(),
                                 T.Normalize(mean=univfd.CLIP_MEAN, std=univfd.CLIP_STD)])
    loader = DataLoader(univfd.Images(paths, image_transform), batch_size=64,
                        num_workers=4, pin_memory=device.type == "cuda")
    values = []
    for images in loader:
        values.append(backbone(images.to(device)).float().cpu().numpy())
    features = np.concatenate(values)
    assert features.shape == (N, 768) and np.isfinite(features).all()
    np.savez(path, features=features)
    print("completed V2 CLIP", flush=True)


@torch.inference_mode()
def extract_dou():
    paths, _ = source_data()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, image_transform = dou.build_model(device)
    dou.scores_or_extract(model, paths, image_transform, "safe_alpha_v2_large", "real", SEEDS, device)


def packed_v2():
    features = torch.load(os.path.join(OUT, "features", f"dataset=arf_val_real_model={BANK[0]}.pt"),
                          map_location="cpu", weights_only=False)
    diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()
    lengths = features.get("scale_lengths") or [diff.shape[1]]
    quant = features["quant_err"].float().numpy()
    quant = np.stack([row.reshape(len(lengths), -1).mean(axis=1) for row in quant])
    rec = features["rec_err"].float().numpy()
    return protocol.scale_tensor(diff, lengths, quant, rec)


def evaluate_qs(seed):
    clip = np.load(univfd.FEATURES)
    v2_clip = torch.tensor(np.load(os.path.join(OUT, "clip_v2.npz"))["features"], dtype=torch.float32)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in BANK}
    v2_packed = {BANK[0]: packed_v2()}
    ref_idx, select_idx, _, _ = protocol.external_split(seed)
    train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
    provenance = dict(np.load(acdd.provenance_path(seed)))
    semantic_train_x = [clip["arf_val_real"][ref_idx]]
    semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
    prov_train = [acdd.stack_provenance(provenance, "arf_val_real", ref_idx, bank=BANK)]
    semantic_val_x = [clip["arf_val_real"][select_idx]]
    semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
    prov_val = [acdd.stack_provenance(provenance, "arf_val_real", select_idx, bank=BANK)]
    for generator in univfd.TRAIN_GENS:
        semantic_train_x.append(clip[generator][train_idx])
        semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
        prov_train.append(acdd.stack_provenance(provenance, generator, train_idx, bank=BANK))
        semantic_val_x.append(clip[generator][val_idx])
        semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
        prov_val.append(acdd.stack_provenance(provenance, generator, val_idx, bank=BANK))
    semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
    semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
    prov_train = torch.tensor(np.concatenate(prov_train), dtype=torch.float32)
    semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
    semantic_val_y = np.concatenate(semantic_val_y)
    prov_val = torch.tensor(np.concatenate(prov_val), dtype=torch.float32)
    torch.manual_seed(seed)
    semantic_head, _ = univfd.train_linear(semantic_train_x.numpy(), semantic_train_y,
                                           (semantic_val_x.numpy(), semantic_val_y), seed,
                                           device=torch.device("cpu"))
    adapter, _ = acdd.train_adapter(semantic_head, semantic_train_x, prov_train, semantic_train_y,
                                    semantic_val_x, prov_val, semantic_val_y, seed, True)
    residualizers = acdd.fit_residualizers(real_packed, ref_idx, select_idx, bank=BANK)
    center, scale = {}, {}
    for model in BANK:
        values = np.stack([acdd.model_values(residualizers[model], image) for image in real_packed[model]])
        center[model] = values[ref_idx].mean(axis=0)
        scale[model] = values[ref_idx].std(axis=0) + 1e-6
    v2_prov = transform.transform_provenance(residualizers, {"v2_real": v2_packed}, center, scale, bank=BANK)
    v2_prov = torch.tensor(acdd.stack_provenance(v2_prov, "v2_real", np.arange(N), bank=BANK))
    fake_tensor = torch.tensor(clip["arf_val_fake"], dtype=torch.float32)
    fake_prov = acdd.stack_provenance(provenance, "arf_val_fake", np.arange(protocol.N_FAKE), bank=BANK)
    anchor_scale = acdd.validation_logit(semantic_head, None, semantic_val_x[:protocol.N_SELECT],
                                         prov_val[:protocol.N_SELECT]).std().item()
    permutation = np.random.RandomState(12000 + seed).permutation(N)
    cal_idx, test_idx = permutation[:1000], permutation[1000:]
    correction_scale, _, _ = acdd.quantile_calibration_scale(
        semantic_head, adapter, v2_clip[cal_idx], v2_prov[cal_idx], anchor_scale=anchor_scale)
    cal_all = acdd.validation_logit_scaled(
        semantic_head, adapter, v2_clip, v2_prov, correction_scale).sigmoid().numpy()
    real = cal_all[test_idx]
    fake = acdd.validation_logit_scaled(
        semantic_head, adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
    cal = cal_all[cal_idx]
    return cal, real, fake, cal_idx, test_idx


def evaluate():
    results = {"config": {
        "seeds": SEEDS, "bank": BANK, "external_real": "2000 unused ImageNetV2 images; old subset300 excluded",
        "protocol": "1000 V2 calibration/1000 V2 test/1000 strict-unknown LlamaGen fake; equal SAFE weights; frozen SAFE-alpha formula",
        "GO": "alpha0.05 TPR>=0.90 and FPR<=0.05; SAFE-alpha AUROC>=fixed SAFE-0.005 and >=DoU-0.005",
    }, "seeds": {}}
    for seed in SEEDS:
        qs_cal, qs_real, qs_fake, cal_idx, test_idx = evaluate_qs(seed)
        dou_all = np.load(dou.score_path("safe_alpha_v2_large", "real", seed))
        dou_cal, dou_real = dou_all[cal_idx], dou_all[test_idx]
        qs_test = np.concatenate([qs_real, qs_fake])
        dou_fake = np.load(dou.score_path("main", "arf_val_fake", seed))
        dou_test = np.concatenate([dou_real, dou_fake])
        y = np.array([0] * len(qs_real) + [1] * len(qs_fake))
        assert np.array_equal(y, np.array([0] * len(dou_real) + [1] * len(dou_fake)))
        p_dou = upper_tail_pvalues(dou_cal, dou_test)
        p_qs = upper_tail_pvalues(qs_cal, qs_test)
        seed_result = {"AUROC": {"DoU": float(roc_auc_score(y, dou_test)),
                                 "QS": float(roc_auc_score(y, qs_test))}, "methods": {}}
        arrays = {"y": y, "p_dou": p_dou, "p_qs": p_qs, "dou": dou_test, "qs": qs_test,
                  "dou_cal": dou_cal, "qs_cal": qs_cal,
                  "external_cal_idx": cal_idx, "external_test_idx": test_idx}
        for method, exponent in (("SAFE", 0.5), ("SAFE-alpha", optimal_exponent(0.05, 1000)["exponent"])):
            safe = merge_evalues([conformal_evalues(p_dou, exponent), conformal_evalues(p_qs, exponent)], [0.5, 0.5])
            learned = optimal_exponent(0.05, 1000) if method == "SAFE-alpha" else None
            seed_result["methods"][method] = {"AUROC": float(roc_auc_score(y, safe))}
            for alpha in (0.05, 0.1, 0.2):
                active_exponent = optimal_exponent(alpha, 1000)["exponent"] if method == "SAFE-alpha" else 0.5
                active = merge_evalues([conformal_evalues(p_dou, active_exponent),
                                        conformal_evalues(p_qs, active_exponent)], [0.5, 0.5])
                seed_result["methods"][method][str(alpha)] = {
                    "FPR": float((active[:1000] >= 1 / alpha).mean()),
                    "TPR": float((active[1000:] >= 1 / alpha).mean())}
                arrays[f"{method}_{alpha}"] = active
            if learned is not None:
                seed_result["methods"][method]["config"] = learned
        results["seeds"][str(seed)] = seed_result
        np.savez(os.path.join(OUT, f"scores_seed{seed}.npz"), **arrays)
        print(f"seed={seed} {seed_result}", flush=True)
    summary = {}
    for method in ("SAFE", "SAFE-alpha"):
        summary[method] = {"AUROC": float(np.mean([
            results["seeds"][str(seed)]["methods"][method]["AUROC"] for seed in SEEDS]))}
        for alpha in (0.05, 0.1, 0.2):
            summary[method][str(alpha)] = {
                "FPR_mean": float(np.mean([results["seeds"][str(seed)]["methods"][method][str(alpha)]["FPR"] for seed in SEEDS])),
                "FPR_max": max(results["seeds"][str(seed)]["methods"][method][str(alpha)]["FPR"] for seed in SEEDS),
                "TPR_mean": float(np.mean([results["seeds"][str(seed)]["methods"][method][str(alpha)]["TPR"] for seed in SEEDS]))}
    summary["DoU"] = {"AUROC": float(np.mean([results["seeds"][str(seed)]["AUROC"]["DoU"] for seed in SEEDS]))}
    summary["QS"] = {"AUROC": float(np.mean([results["seeds"][str(seed)]["AUROC"]["QS"] for seed in SEEDS]))}
    decision = {"alpha_TPR>=0.90": bool(summary["SAFE-alpha"]["0.05"]["TPR_mean"] >= 0.90),
                "alpha_FPR<=0.05": bool(summary["SAFE-alpha"]["0.05"]["FPR_max"] <= 0.05),
                "alpha_vs_SAFE>=-0.005": bool(summary["SAFE-alpha"]["AUROC"] >= summary["SAFE"]["AUROC"] - 0.005),
                "alpha_vs_DoU>=-0.005": bool(summary["SAFE-alpha"]["AUROC"] >= summary["DoU"]["AUROC"] - 0.005)}
    decision["GO"] = bool(all(decision.values()))
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "safe_alpha_v2_large.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


def acquire_gpu():
    if "SAFE_V2_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["SAFE_V2_GPU"]
        from analysis import dart_cycle_external_p3 as gpu_protocol
        gpu_protocol.acquire_gpu()


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("SAFE_V2_STAGE", "prepare")
    if stage == "prepare": prepare()
    elif stage == "ar": extract_ar()
    elif stage in ("clip", "dou"):
        acquire_gpu()
        extract_clip() if stage == "clip" else extract_dou()
    elif stage == "evaluate": evaluate()
    else: raise ValueError(stage)


if __name__ == "__main__":
    main()
