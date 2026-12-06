"""SPIN P0：严格 LlamaGen 留出的空间语义—AR 双向交互。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.spin_features import ar_spatial_maps, dataset_paths, extract_semantic, source_features  # noqa: E402
from analysis.spin_model import AROnly, ConcatInteraction, SPIN, SemanticOnly  # noqa: E402
from analysis.tide_dynamics import predict, train_model  # noqa: E402
from analysis.tide_p0 import baseline_scores  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "spin_p0")
BANK = protocol.UNKNOWN_BANK
SEEDS = (0, 1, 2)
DATASETS = ("arf_val_real", "arf_val_fake") + univfd.TRAIN_GENS


def prepare_features():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    for dataset in DATASETS:
        paths = dataset_paths(dataset)
        semantic_path = os.path.join(OUT, "semantic", f"{dataset}.npy")
        os.makedirs(os.path.dirname(semantic_path), exist_ok=True)
        extract_semantic(paths, semantic_path, device)
        for model in BANK:
            path = os.path.join(OUT, "dynamics", f"{dataset}_{model}.npy")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if os.path.exists(path):
                continue
            output = ar_spatial_maps(source_features(dataset, model)).reshape(len(paths), 256, 3)
            assert output.shape == (len(paths), 256, 3)
            np.save(path + ".tmp", output)
            os.replace(path + ".tmp.npy", path)
            print(f"SPIN dynamics {dataset}/{model}: {output.shape}", flush=True)


def load_dataset(dataset):
    semantic = np.load(os.path.join(OUT, "semantic", f"{dataset}.npy")).astype(np.float32)
    dynamics = np.stack([np.load(os.path.join(OUT, "dynamics", f"{dataset}_{model}.npy")).astype(np.float32)
                         for model in BANK], axis=1)
    return semantic, dynamics


def build_arrays(seed):
    data = {dataset: load_dataset(dataset) for dataset in DATASETS}
    ref_idx, select_idx, _, test_idx = protocol.external_split(seed)
    train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
    semantic_mean = data["arf_val_real"][0][ref_idx].mean(axis=(0, 1))
    semantic_std = data["arf_val_real"][0][ref_idx].std(axis=(0, 1)) + 1e-6
    dynamics_mean = data["arf_val_real"][1][ref_idx].mean(axis=(0, 2))
    dynamics_std = data["arf_val_real"][1][ref_idx].std(axis=(0, 2)) + 1e-6
    def transform(dataset, indices):
        semantic, dynamics = data[dataset]
        return ((semantic[indices] - semantic_mean) / semantic_std,
                (dynamics[indices] - dynamics_mean[None, :, None, :]) / dynamics_std[None, :, None, :])
    train_x = [transform("arf_val_real", ref_idx)]
    train_y = np.zeros(len(ref_idx), dtype=np.float32)
    train_group = np.zeros(len(ref_idx), dtype=np.int64)
    val_x = [transform("arf_val_real", select_idx)]
    val_y = np.zeros(len(select_idx), dtype=np.int64)
    for group, generator in enumerate(univfd.TRAIN_GENS, start=1):
        train_x.append(transform(generator, train_idx))
        train_y = np.concatenate([train_y, np.ones(len(train_idx), dtype=np.float32)])
        train_group = np.concatenate([train_group, np.full(len(train_idx), group)])
        val_x.append(transform(generator, val_idx))
        val_y = np.concatenate([val_y, np.ones(len(val_idx), dtype=np.int64)])
    train_x = (np.concatenate([x[0] for x in train_x]), np.concatenate([x[1] for x in train_x]))
    val_x = (np.concatenate([x[0] for x in val_x]), np.concatenate([x[1] for x in val_x]))
    test_x = (np.concatenate([transform("arf_val_real", test_idx)[0], transform("arf_val_fake", np.arange(1000))[0]]),
              np.concatenate([transform("arf_val_real", test_idx)[1], transform("arf_val_fake", np.arange(1000))[1]]))
    y = np.array([0] * len(test_idx) + [1] * 1000)
    return (train_x, train_y, train_group), (val_x, val_y), (test_x, y)


def main():
    os.makedirs(OUT, exist_ok=True)
    if os.environ.get("SPIN_STAGE", "features") == "features":
        prepare_features()
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {"config": {
        "seeds": SEEDS, "bank": BANK, "source_generators": univfd.TRAIN_GENS,
        "protocol": "strict LlamaGen exclusion; official DoU multilayer patch layer_mu with fixed random projections; 16x16 spatial AR maps; local bidirectional gates; tokenizer dropout0.5; source GroupDRO",
        "GO": "mean SPIN AUROC>=0.80; SPIN-concat>=0.02; SPIN-semantic>=0.02; >=2/3 paired CI positive vs concat; DoU/QS/SAFE descriptive",
    }, "seeds": {}}
    for seed in SEEDS:
        train, validation, (test_x, y) = build_arrays(seed)
        seed_result = {}
        model_classes = {"SPIN": SPIN, "concat": ConcatInteraction,
                         "semantic": SemanticOnly, "AR": AROnly}
        for method, model_class in model_classes.items():
            torch.manual_seed(seed)
            model = model_class()
            model, best_ap, weights = train_model(model, train, validation, seed, device)
            scores = predict(model, test_x, device)
            seed_result[method] = {"AUROC": float(roc_auc_score(y, scores)),
                                   "source_val_AP": best_ap, "group_weights": weights}
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"), y=y, test=scores)
            print(f"seed={seed} {method} {seed_result[method]}", flush=True)
        baselines = baseline_scores(seed)
        safe = np.load(os.path.join(PROJ, "outputs", "safe_evidence_markov", f"scores_seed{seed}.npz"))["safe"]
        baselines["SAFE"] = safe
        for method, scores in baselines.items():
            seed_result[method] = {"AUROC": float(roc_auc_score(y, scores))}
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"), y=y, test=scores)
        spin = np.load(os.path.join(OUT, f"scores_SPIN_seed{seed}.npz"))["test"]
        for baseline, offset in (("concat", 361000), ("semantic", 362000), ("DoU", 363000)):
            baseline_score = np.load(os.path.join(OUT, f"scores_{baseline}_seed{seed}.npz"))["test"]
            delta, interval = paired_boot_macro_fast(
                {"LlamaGen": (y, spin, baseline_score)}, n_boot=2000, seed=offset + seed)
            seed_result[f"SPIN_minus_{baseline}"] = {"delta": delta, "CI95": interval}
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "spin_p0_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    methods = ("SPIN", "concat", "semantic", "AR", "PRADA", "cond_llh", "QS", "DoU", "SAFE")
    summary = {method: float(np.mean([results["seeds"][str(seed)][method]["AUROC"] for seed in SEEDS]))
               for method in methods}
    positive = sum(results["seeds"][str(seed)]["SPIN_minus_concat"]["CI95"][0] > 0 for seed in SEEDS)
    decision = {"mean_SPIN_minus_concat": summary["SPIN"] - summary["concat"],
                "mean_SPIN_minus_semantic": summary["SPIN"] - summary["semantic"],
                "positive_concat_CI_seeds": positive}
    decision["GO"] = bool(summary["SPIN"] >= 0.80 and decision["mean_SPIN_minus_concat"] >= 0.02
                          and decision["mean_SPIN_minus_semantic"] >= 0.02 and positive >= 2)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "spin_p0.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
