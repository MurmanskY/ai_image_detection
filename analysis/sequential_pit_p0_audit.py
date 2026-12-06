"""独立复核 SPIT P0 的 PIT、KS、AUROC 和配对区间。"""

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

OUT = os.path.join(PROJ, "outputs", "sequential_pit_p0")


def manual_ks(pit):
    ordered = np.sort(pit.astype(np.float64), axis=1)
    length = pit.shape[1]
    upper = np.arange(1, length + 1) / length
    lower = np.arange(0, length) / length
    return np.sqrt(length) * np.maximum(upper - ordered, ordered - lower).max(axis=1)


def main():
    archived = json.load(open(os.path.join(OUT, "sequential_pit_p0.json")))
    n = archived["config"]["n_per_class"]
    rng = np.random.RandomState(20261203)
    indices = {"arf_val_real": np.sort(rng.choice(protocol.N_REAL, n, replace=False)),
               "arf_val_fake": np.sort(rng.choice(protocol.N_FAKE, n, replace=False))}
    y = np.array([0] * n + [1] * n)
    bank_spit, bank_prada = [], []
    max_ks_error = max_auroc_error = 0.0
    feature_arrays = 0
    for model in protocol.UNKNOWN_BANK:
        values = []
        for dataset in protocol.DATASETS:
            data = torch.load(os.path.join(OUT, "features", f"dataset={dataset}_model={model}.pt"),
                              map_location="cpu", weights_only=False)
            pit = data["pit"].numpy()
            assert pit.shape == (n, pit.shape[1]) and np.isfinite(pit).all()
            assert np.all((pit >= 0) & (pit <= 1))
            ks = manual_ks(pit)
            assert np.allclose(ks, data["ks"].numpy(), atol=1e-5)
            max_ks_error = max(max_ks_error, float(np.max(np.abs(ks - data["ks"].numpy()))))
            values.append(-data["ks"].numpy())
            feature_arrays += 1
        spit = np.concatenate(values)
        scores = np.load(os.path.join(OUT, f"scores_{model}.npz"))
        assert np.array_equal(scores["y"], y) and np.allclose(scores["spit"], spit)
        prada_values = []
        for dataset in protocol.DATASETS:
            features = torch.load(protocol.feature_path(dataset, model), map_location="cpu", weights_only=False)
            prada_values.append(prada.prada_score(features, model)[indices[dataset]])
        baseline = np.concatenate(prada_values)
        assert np.allclose(scores["prada"], baseline)
        for method, score in (("SPIT_AUROC", spit), ("PRADA_AUROC", baseline)):
            auroc = float(roc_auc_score(y, score))
            assert np.isclose(auroc, archived["per_model"][model][method])
            max_auroc_error = max(max_auroc_error, abs(auroc - archived["per_model"][model][method]))
        bank_spit.append(spit)
        bank_prada.append(baseline)
    bank_spit = np.max(np.stack(bank_spit, axis=1), axis=1)
    bank_prada = np.max(np.stack(bank_prada, axis=1), axis=1)
    saved = np.load(os.path.join(OUT, "scores_bank.npz"))
    assert np.array_equal(saved["y"], y)
    assert np.allclose(saved["spit"], bank_spit) and np.allclose(saved["prada"], bank_prada)
    for method, score in (("SPIT_AUROC", bank_spit), ("PRADA_AUROC", bank_prada)):
        auroc = float(roc_auc_score(y, score))
        assert np.isclose(auroc, archived["bank"][method])
        max_auroc_error = max(max_auroc_error, abs(auroc - archived["bank"][method]))
    delta, interval = paired_boot_macro_fast(
        {"LlamaGen": (y, bank_spit, bank_prada)}, n_boot=2000, seed=241204)
    assert np.isclose(delta, archived["bank"]["delta"])
    assert np.allclose(interval, archived["bank"]["CI95"])
    go = bool(archived["bank"]["SPIT_AUROC"] > 0.65 and delta > 0.05 and interval[0] > 0)
    assert go == archived["decision"]["GO"]
    report = {"feature_arrays": feature_arrays, "score_archives": 4,
              "max_KS_error": max_ks_error, "max_AUROC_error": max_auroc_error,
              "paired_intervals_recomputed": 1, "passed": True}
    with open(os.path.join(OUT, "sequential_pit_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
