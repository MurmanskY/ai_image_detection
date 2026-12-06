"""P0：前缀信息增益曲线（CIGS）的斜率、曲率与早晚期差异。"""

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

OUT = os.path.join(PROJ, "outputs", "causal_information_gain_p0")
N = 64


def curve_features(diff, lengths):
    centers = (np.cumsum(lengths) - np.asarray(lengths) / 2) / sum(lengths)
    split = np.cumsum(lengths)[:-1]
    scale = np.stack([row.mean(axis=1) for row in np.split(diff, split, axis=1)])
    early = scale[:3].mean(axis=0)
    late = scale[-3:].mean(axis=0)
    slope = np.polyfit(centers, scale, 1)[0]
    curvature = np.polyfit(centers, scale, 2)[0]
    return {"late_minus_early": late - early, "slope": slope, "curvature": curvature}


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.RandomState(20261203)
    real_indices = np.sort(rng.choice(protocol.N_REAL, N, replace=False))
    fake_indices = np.sort(rng.choice(protocol.N_FAKE, N, replace=False))
    y = np.array([0] * N + [1] * N)
    output = {"config": {"n_per_class": N, "protocol": "strict LlamaGen exclusion; same cached true-condition likelihood curves"}, "models": {}}
    for model in protocol.UNKNOWN_BANK:
        values = {}
        for dataset, indices in (("arf_val_real", real_indices), ("arf_val_fake", fake_indices)):
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            diff = (features["cond_gt_llh_BL"] - features["uncond_gt_llh_BL"]).float().numpy()
            lengths = features.get("scale_lengths") or [diff.shape[1]]
            values[dataset] = curve_features(diff[indices], lengths)
            values[dataset]["raw_prada"] = prada.prada_score(features, model)[indices]
        record = {}
        for metric_name in ("late_minus_early", "slope", "curvature"):
            scores = np.concatenate([values["arf_val_real"][metric_name], values["arf_val_fake"][metric_name]])
            record[f"{metric_name}_AUROC"] = float(roc_auc_score(y, scores))
        baseline = np.concatenate([values["arf_val_real"]["raw_prada"], values["arf_val_fake"]["raw_prada"]])
        record["raw_prada_AUROC"] = float(roc_auc_score(y, baseline))
        output["models"][model] = record
        np.savez(os.path.join(OUT, f"{model}.npz"), **values)
        print(model, record, flush=True)
    with open(os.path.join(OUT, "causal_information_gain_p0.json"), "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
