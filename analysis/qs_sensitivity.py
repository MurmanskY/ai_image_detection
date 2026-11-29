"""QS-ACDD 的 α、风险预算 τ 和覆盖丢弃概率敏感性分析。"""

import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_sensitivity")
SEEDS = protocol.SEEDS
SETTINGS = [
    {"name": "alpha_0.01", "alpha": 0.01, "tau": 0.5, "dropout": 0.5},
    {"name": "alpha_0.05", "alpha": 0.05, "tau": 0.5, "dropout": 0.5},
    {"name": "alpha_0.10", "alpha": 0.10, "tau": 0.5, "dropout": 0.5},
    {"name": "tau_0.25", "alpha": 0.05, "tau": 0.25, "dropout": 0.5},
    {"name": "tau_0.50", "alpha": 0.05, "tau": 0.5, "dropout": 0.5},
    {"name": "tau_1.00", "alpha": 0.05, "tau": 1.0, "dropout": 0.5},
    {"name": "dropout_0.00", "alpha": 0.05, "tau": 0.5, "dropout": 0.0},
    {"name": "dropout_0.25", "alpha": 0.05, "tau": 0.5, "dropout": 0.25},
    {"name": "dropout_0.50", "alpha": 0.05, "tau": 0.5, "dropout": 0.5},
    {"name": "dropout_0.75", "alpha": 0.05, "tau": 0.5, "dropout": 0.75},
]
METHODS = ["semantic"] + [setting["name"] for setting in SETTINGS]


def score_path(method, seed):
    return os.path.join(OUT, f"scores_{method}_seed{seed}.npz")


def evaluate_scores(semantic_head, adapter, real_tensor, fake_tensor, real_prov, fake_prov,
                    cal_idx, test_idx, alpha, tau, anchor_scale):
    correction_scale, ratio, bound = acdd.quantile_calibration_scale(
        semantic_head, adapter, real_tensor[cal_idx], real_prov[cal_idx],
        threshold=tau, alpha=alpha, beta=0.05, anchor_scale=anchor_scale)
    real_all = acdd.validation_logit_scaled(
        semantic_head, adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
    fake_all = acdd.validation_logit_scaled(
        semantic_head, adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
    cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
    threshold = conformal_tau(cal)
    y = np.array([0] * len(real) + [1] * len(fake))
    scores = np.concatenate([real, fake])
    result = metric(y, scores, len(real), threshold)
    fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
    })
    adapted_raw = acdd.validation_logit_scaled(
        semantic_head, adapter, real_tensor, real_prov, correction_scale)
    semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
    correction = (adapted_raw - semantic_raw)[test_idx]
    tail = float((correction.abs() / (anchor_scale + 1e-6) > tau).float().mean())
    return result, scores, cal, threshold, y, {
        "correction_scale": correction_scale, "correction_ratio": ratio,
        "disagreement_bound": bound, "real_test_correction_tail": tail,
    }


def summarize(results):
    summary = {}
    for method in METHODS:
        aucs, fprs, uppers, tails, bounds = [], [], [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        for seed in SEEDS:
            entry = results["seeds"][str(seed)][method]
            aucs.append(entry["AUROC"])
            fprs.append(entry["FPR"])
            uppers.append(entry["FPR_one_sided_95_upper"])
            tails.append(entry["diagnostics"]["real_test_correction_tail"])
            bounds.append(entry["diagnostics"]["disagreement_bound"])
            for level in tprs:
                tprs[level].append(entry[f"TPR@{level}%FPR"])
        summary[method] = {
            "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs, ddof=1)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_one_sided_95_upper": max(uppers),
            "correction_tail_range": [min(tails), max(tails)],
            "bound": max(bounds),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    return summary


def main():
    os.makedirs(OUT, exist_ok=True)
    clip = np.load(univfd.FEATURES)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in protocol.UNKNOWN_BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in protocol.UNKNOWN_BANK}
    darg_packed = {
        generator: {model: protocol.c2i.pack(generator, model) for model in protocol.UNKNOWN_BANK}
        for generator in univfd.TRAIN_GENS
    }
    results = {"config": {
        "seeds": SEEDS, "settings": SETTINGS,
        "protocol": "same splits and adapter training as QS-ACDD; descriptive sensitivity, no test selection",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance = dict(np.load(acdd.provenance_path(seed))) if os.path.exists(acdd.provenance_path(seed)) \
            else acdd.build_provenance(seed, real_packed, fake_packed, darg_packed)[0]
        semantic_train_x = [clip["arf_val_real"][ref_idx]]
        semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
        prov_train = [acdd.stack_provenance(provenance, "arf_val_real", ref_idx)]
        semantic_val_x = [clip["arf_val_real"][select_idx]]
        semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
        prov_val = [acdd.stack_provenance(provenance, "arf_val_real", select_idx)]
        for generator in univfd.TRAIN_GENS:
            semantic_train_x.append(clip[generator][train_idx])
            semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
            prov_train.append(acdd.stack_provenance(provenance, generator, train_idx))
            semantic_val_x.append(clip[generator][val_idx])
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
        real_tensor = torch.tensor(clip["arf_val_real"], dtype=torch.float32)
        fake_tensor = torch.tensor(clip["arf_val_fake"], dtype=torch.float32)
        real_prov = acdd.stack_provenance(provenance, "arf_val_real", np.arange(protocol.N_REAL))
        fake_prov = acdd.stack_provenance(provenance, "arf_val_fake", np.arange(protocol.N_FAKE))
        anchor_scale = acdd.validation_logit(
            semantic_head, None, semantic_val_x[:protocol.N_SELECT],
            prov_val[:protocol.N_SELECT]).std().item()
        seed_result = {"baseline_val_AP": baseline_ap}
        for setting in SETTINGS:
            adapter, info = acdd.train_adapter(
                semantic_head, semantic_train_x, prov_train, semantic_train_y,
                semantic_val_x, prov_val, semantic_val_y, seed, setting["dropout"])
            result, scores, cal, threshold, y, diagnostics = evaluate_scores(
                semantic_head, adapter, real_tensor, fake_tensor, real_prov, fake_prov,
                cal_idx, test_idx, setting["alpha"], setting["tau"], anchor_scale)
            method = setting["name"]
            seed_result[method] = {**result, "diagnostics": {**info, **diagnostics}}
            np.savez(score_path(method, seed), y=y, test=scores, cal=cal, threshold=threshold,
                     external_cal_idx=cal_idx, external_test_idx=test_idx)
            print(f"seed={seed} {method} AUROC={result['AUROC']:.4f}", flush=True)
        real_all = acdd.validation_logit(semantic_head, None, real_tensor, real_prov).sigmoid().numpy()
        fake_all = acdd.validation_logit(semantic_head, None, fake_tensor, fake_prov).sigmoid().numpy()
        cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
        threshold = conformal_tau(cal)
        y = np.array([0] * len(real) + [1] * len(fake))
        scores = np.concatenate([real, fake])
        seed_result["semantic"] = {**metric(y, scores, len(real), threshold),
                                   "diagnostics": {"real_test_correction_tail": 0.0,
                                                   "disagreement_bound": 0.0}}
        fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
        seed_result["semantic"].update({
            "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
            "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
        })
        np.savez(score_path("semantic", seed), y=y, test=scores, cal=cal, threshold=threshold,
                 external_cal_idx=cal_idx, external_test_idx=test_idx)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "qs_sensitivity_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "qs_sensitivity.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
