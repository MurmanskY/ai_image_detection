"""独立复核 PAD P0 的相关性、AUROC 和配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.prefix_dependence import lag1_abs_correlation  # noqa: E402
import torch  # noqa: E402

SPIT = os.path.join(PROJ, "outputs", "sequential_pit_p0")
OUT = os.path.join(PROJ, "outputs", "prefix_dependence_p0")


def main():
    archived = json.load(open(os.path.join(OUT, "prefix_dependence_p0.json")))
    bank = {method: [] for method in ("PAD", "SPIT", "cond_llh", "PRADA")}
    max_auroc_error = max_delta_error = 0.0
    feature_arrays = interval_count = 0
    for model in protocol.UNKNOWN_BANK:
        saved = np.load(os.path.join(OUT, f"scores_{model}.npz"))
        for dataset in protocol.DATASETS:
            data = torch.load(os.path.join(SPIT, "features", f"dataset={dataset}_model={model}.pt"),
                              map_location="cpu", weights_only=False)
            assert np.allclose(saved["PAD"][:64] if dataset == "arf_val_real" else saved["PAD"][64:],
                               -lag1_abs_correlation(data["pit"].numpy()))
            feature_arrays += 1
        for method in bank:
            auroc = float(roc_auc_score(saved["y"], saved[method]))
            assert np.isclose(auroc, archived["per_model"][model][method])
            max_auroc_error = max(max_auroc_error, abs(auroc - archived["per_model"][model][method]))
            bank[method].append(saved[method])
    bank = {method: np.max(np.stack(values, axis=1), axis=1) for method, values in bank.items()}
    y = saved["y"]
    for baseline, offset in (("PRADA", 331000), ("SPIT", 332000)):
        delta, interval = paired_boot_macro_fast(
            {"LlamaGen": (y, bank["PAD"], bank[baseline])}, n_boot=2000, seed=offset)
        expected = archived["comparisons"][f"PAD_minus_{baseline}"]
        assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
        max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
        interval_count += 1
    report = {"feature_arrays": feature_arrays, "paired_intervals_recomputed": interval_count,
              "max_AUROC_error": max_auroc_error, "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "prefix_dependence_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
