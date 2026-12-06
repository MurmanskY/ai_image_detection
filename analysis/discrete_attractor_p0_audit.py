"""独立复核 DAC P0 的 token、翻转率、AUROC 和配对区间。"""

import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "discrete_attractor_p0")


def main():
    archived = json.load(open(os.path.join(OUT, "discrete_attractor_p0.json")))
    n = archived["config"]["n_per_class"]
    rng = np.random.RandomState(20261203)
    indices = {"arf_val_real": np.sort(rng.choice(protocol.N_REAL, n, replace=False)),
               "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, n, replace=False))}
    y = np.array([0] * n + [1] * n)
    bank = {method: [] for method in ("DAC", "reconstruction", "quantization", "PRADA")}
    max_flip_error = max_auroc_error = max_delta_error = 0.0
    feature_arrays = interval_count = 0
    for model in protocol.UNKNOWN_BANK:
        scores = {method: [] for method in bank}
        for dataset in protocol.DATASETS:
            data = torch.load(os.path.join(OUT, "features", f"dataset={dataset}_model={model}.pt"),
                              map_location="cpu", weights_only=False)
            flip = (data["gt_idx"] != data["rec_idx"]).float().mean(dim=1).numpy()
            assert np.allclose(flip, data["flip"].numpy())
            max_flip_error = max(max_flip_error, float(np.max(np.abs(flip - data["flip"].numpy()))))
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            idx = indices[dataset]
            scores["DAC"].append(-flip)
            scores["reconstruction"].append(features["rec_err"].numpy()[idx])
            scores["quantization"].append(features["quant_err"].float().numpy()[idx].mean(axis=1))
            scores["PRADA"].append(prada.prada_score(features, model)[idx])
            feature_arrays += 1
        for method in bank:
            scores[method] = np.concatenate(scores[method])
            auroc = float(roc_auc_score(y, scores[method]))
            assert np.isclose(auroc, archived["per_model"][model][method])
            max_auroc_error = max(max_auroc_error, abs(auroc - archived["per_model"][model][method]))
            bank[method].append(scores[method])
    bank = {method: np.max(np.stack(values, axis=1), axis=1) for method, values in bank.items()}
    saved = np.load(os.path.join(OUT, "scores_bank.npz"))
    for method, values in bank.items():
        assert np.allclose(saved[method], values)
        auroc = float(roc_auc_score(y, values))
        assert np.isclose(auroc, archived["bank"][method])
        max_auroc_error = max(max_auroc_error, abs(auroc - archived["bank"][method]))
    for baseline, offset in (("PRADA", 311000), ("reconstruction", 312000)):
        delta, interval = paired_boot_macro_fast(
            {"LlamaGen": (y, bank["DAC"], bank[baseline])}, n_boot=2000, seed=offset)
        expected = archived["comparisons"][f"DAC_minus_{baseline}"]
        assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
        max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
        interval_count += 1
    decision = archived["decision"]["GO"]
    go = bool(archived["bank"]["DAC"] >= 0.75
              and archived["comparisons"]["DAC_minus_PRADA"]["delta"] >= 0.05
              and archived["comparisons"]["DAC_minus_reconstruction"]["delta"] >= 0.02
              and archived["comparisons"]["DAC_minus_PRADA"]["CI95"][0] > 0
              and archived["comparisons"]["DAC_minus_reconstruction"]["CI95"][0] > 0)
    assert decision == go
    report = {"feature_arrays": feature_arrays, "paired_intervals_recomputed": interval_count,
              "max_flip_error": max_flip_error, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "discrete_attractor_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
