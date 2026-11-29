"""QS-ACDD 非空参考 bank 子集的描述性性能—成本消融。"""

import itertools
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
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "qs_bank_ablation")
BANK = protocol.UNKNOWN_BANK
SUBSETS = tuple(subset for size in range(1, len(BANK) + 1)
                for subset in itertools.combinations(BANK, size))


def subset_name(subset):
    return "__".join(subset)


def score_path(subset, seed):
    return os.path.join(OUT, f"scores_{subset_name(subset)}_seed{seed}.npz")


def semantic_path(seed):
    return os.path.join(OUT, f"scores_semantic_seed{seed}.npz")


def extraction_costs():
    path = os.path.join(PROJ, "outputs", "qs_compute_cost", "qs_compute_cost.json")
    report = json.load(open(path))["extraction"]["expanded"]
    return {model: report[f".::arf_val_real::{model}"]["median_seconds_per_image"] for model in BANK}


def summarize(results):
    semantic_mean = np.mean([results["seeds"][str(seed)]["semantic"]["AUROC"]
                             for seed in protocol.SEEDS])
    costs = extraction_costs()
    output = {}
    for subset in SUBSETS:
        name = subset_name(subset)
        entries = [results["seeds"][str(seed)][name] for seed in protocol.SEEDS]
        aucs = [entry["AUROC"] for entry in entries]
        output[name] = {
            "models": subset, "bank_size": len(subset),
            "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs, ddof=1)),
            "delta_semantic": float(np.mean(aucs) - semantic_mean),
            "FPR_range": [min(entry["FPR"] for entry in entries),
                          max(entry["FPR"] for entry in entries)],
            "TPR@1%FPR": float(np.mean([entry["TPR@1%FPR"] for entry in entries])),
            "TPR@5%FPR": float(np.mean([entry["TPR@5%FPR"] for entry in entries])),
            "estimated_AR_seconds_per_image": float(sum(costs[model] for model in subset)),
            "correction_tail_max": float(max(entry["diagnostics"]["real_test_correction_tail"]
                                               for entry in entries)),
            "disagreement_bound": float(max(entry["diagnostics"]["disagreement_bound"]
                                              for entry in entries)),
        }
    return output


def paired_tests(results):
    output = {}
    for subset in SUBSETS:
        name = subset_name(subset)
        rows = {}
        for seed in protocol.SEEDS:
            candidate = np.load(score_path(subset, seed))
            baseline = np.load(semantic_path(seed))
            delta, interval = paired_boot_macro_fast(
                {"main": (candidate["y"], candidate["test"], baseline["test"])},
                n_boot=2000, seed=141000 + seed)
            rows[str(seed)] = {"candidate_minus_semantic_bootstrap": delta, "CI95": interval}
        output[name] = rows
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    clip = np.load(univfd.FEATURES)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in BANK}
    darg_packed = {generator: {model: protocol.c2i.pack(generator, model) for model in BANK}
                   for generator in univfd.TRAIN_GENS}
    results = {"config": {
        "seeds": protocol.SEEDS, "bank": BANK, "subsets": SUBSETS,
        "protocol": "same main QS protocol; exhaustive descriptive bank ablation; no test-based deployment selection",
        "cost": "sum of concurrent expanded-feature median shard times; excludes CLIP and is not an isolated benchmark",
        "example": True,
    }, "seeds": {}}
    for seed in protocol.SEEDS:
        ref_idx, select_idx, cal_idx, test_idx = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        provenance = dict(np.load(acdd.provenance_path(seed)))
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
        real_prov = torch.tensor(acdd.stack_provenance(provenance, "arf_val_real", np.arange(protocol.N_REAL)))
        fake_prov = torch.tensor(acdd.stack_provenance(provenance, "arf_val_fake", np.arange(protocol.N_FAKE)))
        anchor_scale = acdd.validation_logit(
            semantic_head, None, semantic_val_x[:protocol.N_SELECT], prov_val[:protocol.N_SELECT]).std().item()
        real_semantic = acdd.validation_logit(semantic_head, None, real_tensor, real_prov).sigmoid().numpy()
        fake_semantic = acdd.validation_logit(semantic_head, None, fake_tensor, fake_prov).sigmoid().numpy()
        cal, real, fake = real_semantic[cal_idx], real_semantic[test_idx], fake_semantic
        threshold = conformal_tau(cal)
        y = np.array([0] * len(real) + [1] * len(fake))
        scores = np.concatenate([real, fake])
        semantic = protocol.metric(y, scores, len(real), threshold)
        fp, fn = int((real > threshold).sum()), int((fake <= threshold).sum())
        semantic.update({"FPR_one_sided_95_upper": protocol.wilson_interval(
            fp, len(real), z=1.6448536269514722)[1], "false_negatives": fn,
            "TPR_at_external_threshold": 1 - fn / len(fake)})
        np.savez(semantic_path(seed), y=y, test=scores, cal=cal, threshold=threshold,
                 external_cal_idx=cal_idx, external_test_idx=test_idx)
        seed_result = {"semantic": semantic, "baseline_val_AP": baseline_ap}
        for subset in SUBSETS:
            indices = [BANK.index(model) for model in subset]
            train_subset, val_subset = prov_train[:, indices], prov_val[:, indices]
            real_subset, fake_subset = real_prov[:, indices], fake_prov[:, indices]
            adapter, info = acdd.train_adapter(
                semantic_head, semantic_train_x, train_subset, semantic_train_y,
                semantic_val_x, val_subset, semantic_val_y, seed, True)
            result, scores, cal, threshold, y, diagnostics = sensitivity.evaluate_scores(
                semantic_head, adapter, real_tensor, fake_tensor, real_subset, fake_subset,
                cal_idx, test_idx, 0.05, 0.5, anchor_scale)
            name = subset_name(subset)
            seed_result[name] = {**result, "diagnostics": {**info, **diagnostics}}
            np.savez(score_path(subset, seed), y=y, test=scores, cal=cal, threshold=threshold,
                     models=np.array(subset), external_cal_idx=cal_idx, external_test_idx=test_idx)
            print(f"bank seed={seed} {name} AUROC={result['AUROC']:.4f}", flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "qs_bank_ablation_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    results["paired"] = paired_tests(results)
    with open(os.path.join(OUT, "qs_bank_ablation.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
