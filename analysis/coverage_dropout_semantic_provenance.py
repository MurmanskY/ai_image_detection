"""ACDD：语义锚定的覆盖丢弃语义—取证适配器。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.cycle_residual_stats import ConditionalResidualizer  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "coverage_dropout_semantic_provenance")
SEEDS = protocol.SEEDS
BANK = protocol.UNKNOWN_BANK
METHODS = ("semantic", "fusion_plain", "fusion_coverage", "fusion_risk_constrained",
           "fusion_calibrated_gate", "fusion_quantile_gate")
PROVENANCE_DIM = 4


def provenance_path(seed):
    return os.path.join(OUT, f"provenance_seed{seed}.npz")


def score_path(method, seed):
    return os.path.join(OUT, f"scores_{method}_seed{seed}.npz")


def fit_residualizers(real_packed, ref_idx, select_idx, bank=None):
    output = {}
    for model in BANK if bank is None else tuple(bank):
        reference = [real_packed[model][i] for i in ref_idx]
        selection = [real_packed[model][i] for i in select_idx]
        output[model] = {
            "q": ConditionalResidualizer("q").fit(reference, selection),
            "lq": ConditionalResidualizer("lq").fit(reference, selection),
        }
    return output


def model_values(residualizers, image):
    reconstruction = residualizers["q"].components(image, "reconstruction")
    quantization = float(np.mean(image[:, 18]) / residualizers["q"].residual_scale)
    residual_q = residualizers["q"].components(image, "cycle_residual")
    residual_lq = residualizers["lq"].components(image, "cycle_residual")
    return np.asarray([reconstruction, quantization, residual_q, residual_lq], dtype=np.float32)


def build_provenance(seed, real_packed, fake_packed, darg_packed, cache_path=None):
    ref_idx, select_idx, _, _ = protocol.external_split(seed)
    residualizers = fit_residualizers(real_packed, ref_idx, select_idx)
    arrays, diagnostics = {}, {}
    for model in BANK:
        datasets = {"arf_val_real": real_packed[model], "arf_val_fake": fake_packed[model]}
        datasets.update({name: images[model] for name, images in darg_packed.items()})
        for name, images in datasets.items():
            values = np.stack([model_values(residualizers[model], image) for image in images])
            if name == "arf_val_real":
                center = values[ref_idx].mean(axis=0)
                scale = values[ref_idx].std(axis=0) + 1e-6
            arrays[f"{model}::{name}"] = (values - center) / scale
        diagnostics[model] = {
            "q_R2": residualizers[model]["q"].selection_r2,
            "lq_R2": residualizers[model]["lq"].selection_r2,
        }
    np.savez(cache_path or provenance_path(seed), **arrays)
    return arrays, diagnostics


def stack_provenance(arrays, name, indices, bank=BANK):
    return np.stack([arrays[f"{model}::{name}"][indices] for model in bank], axis=1)


def aggregate(provenance, mask=None):
    provenance = torch.as_tensor(provenance, dtype=torch.float32)
    if mask is None:
        mask = np.ones(provenance.shape[:2], dtype=bool)
    if isinstance(mask, np.ndarray):
        mask = torch.tensor(mask, dtype=torch.bool, device=provenance.device)
    mask = mask.to(provenance.device)
    weights = mask.unsqueeze(-1).to(provenance.dtype)
    mean = (provenance * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
    maximum = provenance.masked_fill(~mask.unsqueeze(-1), -1e6).max(dim=1).values
    return torch.cat([mean, maximum], dim=-1)


class AttentionAdapter(torch.nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.scorer = torch.nn.Linear(dimension, 1)
        self.corrector = torch.nn.Sequential(
            torch.nn.Linear(dimension * 2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        torch.nn.init.zeros_(self.corrector[-1].weight)
        torch.nn.init.zeros_(self.corrector[-1].bias)

    def forward(self, provenance, mask=None):
        provenance = torch.as_tensor(provenance, dtype=torch.float32)
        if mask is None:
            mask = torch.ones(provenance.shape[:2], dtype=torch.bool, device=provenance.device)
        weights = self.scorer(provenance).squeeze(-1)
        weights = weights.masked_fill(~mask, -1e9).softmax(dim=1)
        mean = (provenance * weights.unsqueeze(-1)).sum(dim=1)
        maximum = provenance.masked_fill(~mask.unsqueeze(-1), -1e6).max(dim=1).values
        return self.corrector(torch.cat([mean, maximum], dim=-1))


def validation_logit(semantic_head, adapter, semantic, provenance, dropout=False, attention=False):
    with torch.inference_mode():
        anchor = semantic_head(semantic).squeeze(-1)
        if adapter is None:
            correction = torch.zeros_like(anchor)
        elif attention:
            correction = adapter(provenance).squeeze(-1)
        else:
            correction = adapter(aggregate(provenance)).squeeze(-1)
    return anchor + correction


def validation_logit_scaled(semantic_head, adapter, semantic, provenance, scale=1.0, attention=False):
    with torch.inference_mode():
        anchor = semantic_head(semantic).squeeze(-1)
        if adapter is None:
            correction = torch.zeros_like(anchor)
        elif attention:
            correction = adapter(provenance).squeeze(-1)
        else:
            correction = adapter(aggregate(provenance)).squeeze(-1)
    return anchor + float(scale) * correction


def calibration_gate(semantic_head, adapter, semantic, provenance, threshold=0.5):
    with torch.inference_mode():
        anchor = semantic_head(semantic).squeeze(-1)
        correction = adapter(aggregate(provenance)).squeeze(-1)
        ratio = (correction.abs().median() / (anchor.std() + 1e-6)).item()
    return bool(ratio <= threshold), float(ratio)


def quantile_calibration_gate(semantic_head, adapter, semantic, provenance,
                              threshold=0.5, alpha=0.05, beta=0.05, anchor_scale=None):
    with torch.inference_mode():
        anchor = semantic_head(semantic).squeeze(-1)
        correction = adapter(aggregate(provenance)).squeeze(-1)
        scale = anchor.std() if anchor_scale is None else float(anchor_scale)
        ratio = (correction.abs().quantile(1.0 - alpha) / (scale + 1e-6)).item()
        bound = alpha + float(np.sqrt(np.log(2.0 / beta) / (2.0 * len(anchor))))
    return bool(ratio <= threshold), float(ratio), bound


def quantile_calibration_scale(semantic_head, adapter, semantic, provenance,
                               threshold=0.5, alpha=0.05, beta=0.05, anchor_scale=None,
                               attention=False):
    with torch.inference_mode():
        anchor = semantic_head(semantic).squeeze(-1)
        if attention:
            correction = adapter(provenance).squeeze(-1)
        else:
            correction = adapter(aggregate(provenance)).squeeze(-1)
        scale = anchor.std() if anchor_scale is None else float(anchor_scale)
        quantile = correction.abs().quantile(1.0 - alpha).item()
        correction_scale = min(1.0, threshold * scale / (quantile + 1e-12))
        ratio = quantile / (scale + 1e-6)
        bound = alpha + float(np.sqrt(np.log(2.0 / beta) / (2.0 * len(anchor))))
    return float(correction_scale), float(ratio), bound


def train_adapter(semantic_head, semantic_train, provenance_train, labels,
                  semantic_val, provenance_val, val_labels, seed, coverage_dropout,
                  provenance_dim=PROVENANCE_DIM, risk_constrained=False, attention=False):
    torch.manual_seed(seed)
    if attention:
        adapter = AttentionAdapter(provenance_dim)
    else:
        adapter = torch.nn.Sequential(
            torch.nn.Linear(provenance_dim * 2, 16), torch.nn.ReLU(), torch.nn.Linear(16, 1))
        torch.nn.init.zeros_(adapter[-1].weight)
        torch.nn.init.zeros_(adapter[-1].bias)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=3e-3, weight_decay=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    rng = np.random.RandomState(seed + 3000)
    initial_scores = validation_logit(
        semantic_head, adapter, semantic_val, provenance_val, attention=attention).numpy()
    initial_ap = average_precision_score(val_labels, initial_scores)
    initial_auc = roc_auc_score(val_labels, initial_scores)
    best_ap = initial_ap
    best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
    for _ in range(20):
        order = rng.permutation(len(labels))
        dropout_probability = 0.5 if coverage_dropout is True else float(coverage_dropout)
        for start in range(0, len(order), 64):
            indices = torch.tensor(order[start:start + 64], dtype=torch.long)
            batch_prov = provenance_train[indices]
            if dropout_probability > 0:
                mask = torch.tensor(rng.rand(*batch_prov.shape[:2]) < dropout_probability, dtype=torch.bool)
                empty = ~mask.any(dim=1)
                if empty.any():
                    mask[empty, 0] = True
            else:
                mask = None
            optimizer.zero_grad()
            with torch.inference_mode():
                anchor = semantic_head(semantic_train[indices]).squeeze(-1)
            if attention:
                correction = adapter(batch_prov, mask).squeeze(-1)
            else:
                correction = adapter(aggregate(batch_prov, mask)).squeeze(-1)
            logit = anchor + correction
            loss = criterion(logit, labels[indices])
            loss.backward()
            optimizer.step()
        scores = validation_logit(
            semantic_head, adapter, semantic_val, provenance_val, attention=attention).numpy()
        ap = average_precision_score(val_labels, scores)
        auc = roc_auc_score(val_labels, scores)
        if ap > best_ap and (not risk_constrained or auc >= initial_auc):
            best_ap = ap
            best_state = {key: value.detach().clone() for key, value in adapter.state_dict().items()}
    adapter.load_state_dict(best_state)
    return adapter.eval(), {"initial_val_AP": initial_ap, "best_val_AP": best_ap,
                            "initial_val_AUROC": initial_auc,
                            "risk_constrained": risk_constrained}


def summarize(results):
    summary = {}
    for method in METHODS:
        aucs, fprs, uppers = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        for seed in SEEDS:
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


def paired_tests():
    output = {}
    for method in METHODS[1:]:
        rows = {}
        for seed in SEEDS:
            candidate = np.load(score_path(method, seed))
            baseline = np.load(score_path("semantic", seed))
            paired = {"LlamaGen": (candidate["y"], candidate["test"], baseline["test"])}
            delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=101000 + seed)
            rows[str(seed)] = {"candidate_minus_semantic_bootstrap": delta, "CI95": interval}
        output[f"{method}_vs_semantic"] = rows
    rows = {}
    for seed in SEEDS:
        candidate = np.load(score_path("fusion_coverage", seed))
        baseline = np.load(score_path("fusion_plain", seed))
        paired = {"LlamaGen": (candidate["y"], candidate["test"], baseline["test"])}
        delta, interval = paired_boot_macro_fast(paired, n_boot=2000, seed=102000 + seed)
        rows[str(seed)] = {"coverage_minus_plain_bootstrap": delta, "CI95": interval}
    output["coverage_vs_plain"] = rows
    return output


def decision(results, paired):
    summary = results["summary"]
    method = "fusion_quantile_gate"
    deltas = [a - b for a, b in zip(summary[method]["AUROC_per_seed"],
                                    summary["semantic"]["AUROC_per_seed"])]
    positive = [paired[f"{method}_vs_semantic"][str(seed)]["CI95"][0] > 0 for seed in SEEDS]
    criteria = {
        "mean_delta>=0.005": bool(np.mean(deltas) >= 0.005),
        "at_least_4_of_5_paired_CI_positive": bool(sum(positive) >= 4),
        "TPR@5_noninferior_by_0.005": bool(summary[method]["TPR@5%FPR"] >=
                                           summary["semantic"]["TPR@5%FPR"] - 0.005),
        "max_FPR<=10%": bool(summary[method]["FPR_range"][1] <= 0.10),
    }
    plain_delta = (summary["fusion_coverage"]["mean"] - summary["fusion_plain"]["mean"])
    return {"mean_quantile_gate_delta": float(np.mean(deltas)),
            "positive_CI_seeds": int(sum(positive)),
            "coverage_minus_plain": float(plain_delta), "criteria": criteria,
            "GO": bool(all(criteria.values()))}


def evaluate():
    os.makedirs(OUT, exist_ok=True)
    clip = np.load(univfd.FEATURES)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in BANK}
    darg_packed = {
        generator: {model: protocol.c2i.pack(generator, model) for model in BANK}
        for generator in univfd.TRAIN_GENS
    }
    results = {"config": {
        "seeds": SEEDS, "bank": BANK, "methods": METHODS,
        "protocol": "same CLIP features, real reference/selection and DARG non-LlamaGen fake; fixed external tests",
        "adapter": "frozen semantic anchor + 8-dim mean/max provenance adapter; zero-output initialization; validation fallback",
        "coverage_dropout": "independently mask each reference model with p=0.5 per training sample; full bank at validation/test",
        "GO": "coverage vs semantic: mean AUROC delta>=.005, >=4/5 paired CI positive, TPR@5 noninferior .005, maxFPR<=.10",
        "example": True,
    }, "seeds": {}}
    for seed in SEEDS:
        ref_idx, select_idx, cal_idx, test_idx = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        if os.path.exists(provenance_path(seed)):
            provenance = dict(np.load(provenance_path(seed)))
            diagnostics = None
        else:
            provenance, diagnostics = build_provenance(seed, real_packed, fake_packed, darg_packed)
        semantic_train_x = [clip["arf_val_real"][ref_idx]]
        semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
        prov_train = [stack_provenance(provenance, "arf_val_real", ref_idx)]
        semantic_val_x = [clip["arf_val_real"][select_idx]]
        semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
        prov_val = [stack_provenance(provenance, "arf_val_real", select_idx)]
        for generator in univfd.TRAIN_GENS:
            semantic_train_x.append(clip[generator][train_idx])
            semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
            prov_train.append(stack_provenance(provenance, generator, train_idx))
            semantic_val_x.append(clip[generator][val_idx])
            semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
            prov_val.append(stack_provenance(provenance, generator, val_idx))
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
        seed_result = {"baseline_val_AP": baseline_val_ap, "adapters": {},
                       "residualizer_diagnostics": diagnostics}
        for method, dropout in (("fusion_plain", False), ("fusion_coverage", True),
                                ("fusion_risk_constrained", True), ("fusion_calibrated_gate", True),
                                ("fusion_quantile_gate", True)):
            adapter, adapter_info = train_adapter(
                semantic_head, semantic_train_x, prov_train, semantic_train_y,
                semantic_val_x, prov_val, semantic_val_y, seed + (100 if dropout else 0), dropout,
                risk_constrained=method == "fusion_risk_constrained")
            real_tensor = torch.tensor(clip["arf_val_real"], dtype=torch.float32)
            fake_tensor = torch.tensor(clip["arf_val_fake"], dtype=torch.float32)
            real_prov = stack_provenance(provenance, "arf_val_real", np.arange(protocol.N_REAL))
            fake_prov = stack_provenance(provenance, "arf_val_fake", np.arange(protocol.N_FAKE))
            active_adapter = adapter
            correction_scale = 1.0
            if method == "fusion_calibrated_gate":
                enabled, ratio = calibration_gate(
                    semantic_head, adapter, semantic_val_x[:protocol.N_SELECT],
                    prov_val[:protocol.N_SELECT])
                active_adapter = adapter if enabled else None
                adapter_info.update({"gate_enabled": enabled, "correction_ratio": ratio})
            elif method == "fusion_quantile_gate":
                anchor_scale = validation_logit(
                    semantic_head, None, semantic_val_x[:protocol.N_SELECT],
                    prov_val[:protocol.N_SELECT]).std().item()
                correction_scale, ratio, bound = quantile_calibration_scale(
                    semantic_head, adapter, real_tensor[cal_idx], real_prov[cal_idx],
                    anchor_scale=anchor_scale)
                adapted_raw = validation_logit_scaled(
                    semantic_head, adapter, real_tensor, real_prov, correction_scale)
                semantic_raw = validation_logit(semantic_head, None, real_tensor, real_prov)
                correction = (adapted_raw - semantic_raw)[test_idx]
                correction_tail = float((correction.abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
                adapter_info.update({"correction_scale": correction_scale,
                                     "correction_ratio": ratio,
                                     "disagreement_bound": bound,
                                     "real_test_correction_tail": correction_tail})
            real_all = validation_logit_scaled(
                semantic_head, active_adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
            fake_all = validation_logit_scaled(
                semantic_head, active_adapter, fake_tensor, fake_prov, correction_scale).sigmoid().numpy()
            cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all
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
            seed_result["adapters"][method] = adapter_info
        semantic_scores = validation_logit(
            semantic_head, None, real_tensor, real_prov).sigmoid().numpy()
        semantic_fake = validation_logit(
            semantic_head, None, fake_tensor, fake_prov).sigmoid().numpy()
        cal, real, fake = semantic_scores[cal_idx], semantic_scores[test_idx], semantic_fake
        tau = conformal_tau(cal)
        y = np.array([0] * len(real) + [1] * len(fake))
        scores = np.concatenate([real, fake])
        seed_result["semantic"] = metric(y, scores, len(real), tau)
        fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
        seed_result["semantic"].update({
            "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
            "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
        })
        np.savez(score_path("semantic", seed), y=y, test=scores, cal=cal, threshold=tau,
                 external_cal_idx=cal_idx, external_test_idx=test_idx)
        results["seeds"][str(seed)] = seed_result
        print(f"seed={seed} " + "; ".join(
            f"{method}={seed_result[method]['AUROC']:.4f}" for method in METHODS) +
            f" adapters={seed_result['adapters']}", flush=True)
        with open(os.path.join(OUT, "coverage_dropout_semantic_provenance_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests()
    results["decision"] = decision(results, results["paired"])
    with open(os.path.join(OUT, "coverage_dropout_semantic_provenance.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)
    print(json.dumps(results["decision"], indent=2), flush=True)


def main():
    evaluate()


if __name__ == "__main__":
    main()
