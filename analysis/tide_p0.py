"""TIDE P0：跨 tokenizer 动态表示的 LlamaGen 严格留出验证。"""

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
from analysis import dou_official as dou  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.tide_dynamics import (DynamicsEncoder, StaticDynamics, binned_means, predict, train_model)  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "tide_p0")
BANK = protocol.UNKNOWN_BANK
SEEDS = (0, 1, 2)
BINS = 8


def raw_path(dataset, model):
    return os.path.join(OUT, "raw", f"{dataset}_{model}.npy")


def raw_dynamics(dataset, model):
    path = raw_path(dataset, model)
    if os.path.exists(path):
        return np.load(path)
    source_path = protocol.feature_path(dataset, model) if dataset in protocol.DATASETS else os.path.join(
        protocol.c2i.FEAT_DIR, f"dataset={dataset}_model={model}.pt")
    features = torch.load(source_path, map_location="cpu", weights_only=False)
    n = len(features["cond_gt_llh_BL"]) if dataset in protocol.DATASETS else protocol.c2i.sample_count(dataset)
    channels = [binned_means(features[key][:n].float().numpy(), BINS)
                for key in ("cond_gt_llh_BL", "uncond_gt_llh_BL", "quant_err")]
    output = np.stack(channels, axis=-1)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path + ".tmp", output)
    os.replace(path + ".tmp.npy", path)
    print(f"dynamics {dataset}/{model}: {output.shape}", flush=True)
    return output


def build_arrays(seed):
    raw = {model: {dataset: raw_dynamics(dataset, model)
                   for dataset in ("arf_val_real", "arf_val_fake") + univfd.TRAIN_GENS} for model in BANK}
    ref_idx, select_idx, _, test_idx = protocol.external_split(seed)
    train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
    mean, std = {}, {}
    for model in BANK:
        reference = raw[model]["arf_val_real"][ref_idx]
        mean[model] = reference.mean(axis=0)
        std[model] = reference.std(axis=0) + 1e-6
    def transform(dataset, indices):
        return np.stack([(raw[model][dataset][indices] - mean[model]) / std[model] for model in BANK], axis=1)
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
    train_x = np.concatenate(train_x).astype(np.float32)
    val_x = np.concatenate(val_x).astype(np.float32)
    test_x = np.concatenate([transform("arf_val_real", test_idx),
                             transform("arf_val_fake", np.arange(protocol.N_FAKE))]).astype(np.float32)
    y = np.array([0] * len(test_idx) + [1] * protocol.N_FAKE)
    return (train_x, train_y, train_group), (val_x, val_y), (test_x, y)


def baseline_scores(seed):
    _, _, _, test_idx = protocol.external_split(seed)
    prada_values, cond_values = [], []
    for model in BANK:
        real = torch.load(protocol.feature_path("arf_val_real", model), map_location="cpu", weights_only=False)
        fake = torch.load(protocol.feature_path("arf_val_fake", model), map_location="cpu", weights_only=False)
        prada_values.append(np.concatenate([prada.prada_score(real, model)[test_idx],
                                            prada.prada_score(fake, model)]))
        cond_values.append(np.concatenate([real["cond_gt_llh_BL"].float().numpy()[test_idx].mean(axis=1),
                                           fake["cond_gt_llh_BL"].float().numpy().mean(axis=1)]))
    return {"PRADA": np.max(np.stack(prada_values, axis=1), axis=1),
            "cond_llh": np.max(np.stack(cond_values, axis=1), axis=1),
            "QS": np.load(sensitivity.score_path("alpha_0.05", seed))["test"],
            "DoU": np.load(os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz"))["test"]}


def main():
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = {"config": {
        "seeds": SEEDS, "bank": BANK, "source_generators": univfd.TRAIN_GENS, "bins": BINS,
        "protocol": "strict LlamaGen exclusion; 300 real train/200 real selection/2500 real test; 100 train+50 val fake per source; shared dynamics Transformer; tokenizer dropout0.5; source GroupDRO; static MLP ablation",
        "GO": "mean TIDE AUROC>=0.80; TIDE-static>=0.02 with >=2/3 paired CI positive; TIDE-PRADA>=0.05; QS/DoU descriptive",
    }, "seeds": {}}
    for seed in SEEDS:
        train, validation, (test_x, y) = build_arrays(seed)
        seed_result = {}
        for method in ("TIDE", "static"):
            torch.manual_seed(seed)
            model = DynamicsEncoder() if method == "TIDE" else StaticDynamics()
            model, best_ap, weights = train_model(model, train, validation, seed, device)
            scores = predict(model, test_x, device)
            seed_result[method] = {"AUROC": float(roc_auc_score(y, scores)),
                                   "source_val_AP": best_ap, "group_weights": weights}
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"), y=y, test=scores)
            print(f"seed={seed} {method} {seed_result[method]}", flush=True)
        baselines = baseline_scores(seed)
        for method, scores in baselines.items():
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"), y=y, test=scores)
            seed_result[method] = {"AUROC": float(roc_auc_score(y, scores))}
        for baseline, offset in (("static", 351000), ("PRADA", 352000)):
            tide = np.load(os.path.join(OUT, f"scores_TIDE_seed{seed}.npz"))["test"]
            baseline_score = np.load(os.path.join(OUT, f"scores_static_seed{seed}.npz"))["test"] \
                if baseline == "static" else baselines[baseline]
            delta, interval = paired_boot_macro_fast(
                {"LlamaGen": (y, tide, baseline_score)}, n_boot=2000, seed=offset + seed)
            seed_result[f"TIDE_minus_{baseline}"] = {"delta": delta, "CI95": interval}
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "tide_p0_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    methods = ("TIDE", "static", "PRADA", "cond_llh", "QS", "DoU")
    summary = {method: float(np.mean([results["seeds"][str(seed)][method]["AUROC"] for seed in SEEDS]))
               for method in methods}
    positive = sum(results["seeds"][str(seed)]["TIDE_minus_static"]["CI95"][0] > 0 for seed in SEEDS)
    decision = {"mean_TIDE_minus_static": summary["TIDE"] - summary["static"],
                "mean_TIDE_minus_PRADA": summary["TIDE"] - summary["PRADA"],
                "positive_static_CI_seeds": positive}
    decision["GO"] = bool(summary["TIDE"] >= 0.80 and decision["mean_TIDE_minus_static"] >= 0.02
                          and positive >= 2 and decision["mean_TIDE_minus_PRADA"] >= 0.05)
    results["summary"], results["decision"] = summary, decision
    with open(os.path.join(OUT, "tide_p0.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({"summary": summary, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
