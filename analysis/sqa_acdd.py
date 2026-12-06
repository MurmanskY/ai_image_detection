"""SQA-ACDD P0：独立源风险证书驱动的选择性 QS 适配。"""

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
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.sqa_certificate import adaptation_certified  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "sqa_acdd")
SEEDS = protocol.SEEDS


def brier_difference(semantic, adapted, label):
    return (adapted - semantic) * (adapted + semantic - 2 * label)


def evaluate_seed(seed):
    clip = np.load(univfd.FEATURES)
    provenance = dict(np.load(acdd.provenance_path(seed)))
    ref_idx, select_idx, cal_idx, test_idx = protocol.external_split(seed)
    train_idx, val_idx, source_fake_idx = protocol.c2i.fake_split(seed)
    source_real_idx, final_cal_idx = cal_idx[:1000], cal_idx[1000:]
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
    semantic_head, _ = univfd.train_linear(
        semantic_train_x.numpy(), semantic_train_y,
        (semantic_val_x.numpy(), semantic_val_y), seed, device=torch.device("cpu"))
    adapter, _ = acdd.train_adapter(
        semantic_head, semantic_train_x, prov_train, semantic_train_y,
        semantic_val_x, prov_val, semantic_val_y, seed + 100, True)
    anchor_scale = acdd.validation_logit(
        semantic_head, None, semantic_val_x[:protocol.N_SELECT], prov_val[:protocol.N_SELECT]).std().item()
    real_tensor = torch.tensor(clip["arf_val_real"], dtype=torch.float32)
    real_prov = acdd.stack_provenance(provenance, "arf_val_real", np.arange(protocol.N_REAL))
    correction_scale, correction_ratio, dkw_bound = acdd.quantile_calibration_scale(
        semantic_head, adapter, real_tensor[final_cal_idx], real_prov[final_cal_idx],
        anchor_scale=anchor_scale)

    def scores(features, provenance_values):
        semantic = acdd.validation_logit(semantic_head, None, features, provenance_values).sigmoid().numpy()
        adapted = acdd.validation_logit_scaled(
            semantic_head, adapter, features, provenance_values, correction_scale).sigmoid().numpy()
        return semantic, adapted

    source_real_semantic, source_real_qs = scores(real_tensor[source_real_idx], real_prov[source_real_idx])
    source_real_diff = brier_difference(source_real_semantic, source_real_qs, 0)
    certificate_inputs = []
    certificate_arrays = {"source_real_diff": source_real_diff}
    for generator in univfd.TRAIN_GENS:
        features = torch.tensor(clip[generator][source_fake_idx], dtype=torch.float32)
        prov = acdd.stack_provenance(provenance, generator, source_fake_idx)
        semantic, adapted = scores(features, prov)
        fake_diff = brier_difference(semantic, adapted, 1)
        certificate_inputs.append((source_real_diff, fake_diff))
        certificate_arrays[f"source_fake_{generator}"] = fake_diff
    certified, certificate_rows = adaptation_certified(certificate_inputs)

    fake_tensor = torch.tensor(clip["arf_val_fake"], dtype=torch.float32)
    fake_prov = acdd.stack_provenance(provenance, "arf_val_fake", np.arange(protocol.N_FAKE))
    semantic_real, qs_real = scores(real_tensor, real_prov)
    semantic_fake, qs_fake = scores(fake_tensor, fake_prov)
    sqa_real = qs_real if certified else semantic_real
    sqa_fake = qs_fake if certified else semantic_fake
    methods = {"semantic": (semantic_real, semantic_fake),
               "QS": (qs_real, qs_fake), "SQA": (sqa_real, sqa_fake)}
    result = {"certified": certified,
              "certificate": [dict(generator=generator, **row)
                              for generator, row in zip(univfd.TRAIN_GENS, certificate_rows)],
              "correction_scale": correction_scale, "correction_ratio": correction_ratio,
              "dkw_bound": dkw_bound}
    scores_saved = {}
    for method, (real_all, fake_all) in methods.items():
        cal = real_all[final_cal_idx]
        real = real_all[test_idx]
        fake = fake_all
        tau = conformal_tau(cal)
        y = np.array([0] * len(real) + [1] * len(fake))
        values = np.concatenate([real, fake])
        metrics = protocol.metric(y, values, len(real), tau)
        fp = int((real > tau).sum())
        metrics["FPR_one_sided_95_upper"] = protocol.wilson_interval(
            fp, len(real), z=1.6448536269514722)[1]
        result[method] = metrics
        scores_saved[method] = values
    semantic_raw = acdd.validation_logit(semantic_head, None, real_tensor, real_prov)
    qs_raw = acdd.validation_logit_scaled(
        semantic_head, adapter, real_tensor, real_prov, correction_scale)
    result["real_test_correction_tail"] = float(
        ((qs_raw - semantic_raw)[test_idx].abs() / (anchor_scale + 1e-6) > 0.5).float().mean())
    np.savez(os.path.join(OUT, f"scores_seed{seed}.npz"), y=y, **scores_saved, **certificate_arrays,
             external_cal_idx=final_cal_idx, external_test_idx=test_idx)
    return result


def main():
    os.makedirs(OUT, exist_ok=True)
    results = {"config": {
        "seeds": SEEDS, "protocol": "frozen SQA-ACDD P0; independent 1000 real+100/source fake certificate; 2000 real calibration; 2500 real/1000 fake test",
        "GO": "mean SQA>=QS-0.005; SQA>=semantic+0.005 and >=4/5 paired CI positive; report certificate coverage and selective value",
    }, "seeds": {}}
    for seed in SEEDS:
        result = evaluate_seed(seed)
        y = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))["y"]
        sqa = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))["SQA"]
        for baseline, offset in (("QS", 371000), ("semantic", 372000)):
            baseline_scores = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))[baseline]
            delta, interval = paired_boot_macro_fast(
                {"LlamaGen": (y, sqa, baseline_scores)}, n_boot=2000, seed=offset + seed)
            result[f"SQA_minus_{baseline}"] = {"delta": delta, "CI95": interval}
        results["seeds"][str(seed)] = result
        print(f"seed={seed} certified={result['certified']} SQA={result['SQA']['AUROC']:.5f} QS={result['QS']['AUROC']:.5f} semantic={result['semantic']['AUROC']:.5f}", flush=True)
    summary = {}
    for method in ("semantic", "QS", "SQA"):
        aucs = [results["seeds"][str(seed)][method]["AUROC"] for seed in SEEDS]
        summary[method] = {"mean": float(np.mean(aucs)), "std": float(np.std(aucs, ddof=1)),
                           "FPR_range": [min(results["seeds"][str(seed)][method]["FPR"] for seed in SEEDS),
                                         max(results["seeds"][str(seed)][method]["FPR"] for seed in SEEDS)]}
    positive = sum(results["seeds"][str(seed)]["SQA_minus_semantic"]["CI95"][0] > 0 for seed in SEEDS)
    certified_count = sum(results["seeds"][str(seed)]["certified"] for seed in SEEDS)
    decision = {"mean_SQA_minus_QS": summary["SQA"]["mean"] - summary["QS"]["mean"],
                "mean_SQA_minus_semantic": summary["SQA"]["mean"] - summary["semantic"]["mean"],
                "positive_semantic_CI_seeds": positive, "certified_seeds": certified_count,
                "selection_has_effect": bool(0 < certified_count < len(SEEDS))}
    decision["GO"] = bool(decision["mean_SQA_minus_QS"] >= -0.005
                          and decision["mean_SQA_minus_semantic"] >= 0.005 and positive >= 4)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "sqa_acdd.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
