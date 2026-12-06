"""独立复核 CIGS P1 的全部逐图分数、AUROC 与配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "causal_information_gain_p1")
SEEDS = (0, 1, 2)


def main():
    results = json.load(open(os.path.join(OUT, "causal_information_gain_p1.json")))
    counts, max_error = 0, 0.0
    for seed in SEEDS:
        for name in ("main", "p3"):
            entries = [np.load(os.path.join(OUT, f"{name}_seed{seed}_{index}.npz")) for index in range(3 if name == "main" else 10)]
            auroc = float(np.mean([roc_auc_score(entry["y"], entry["curvature"]) for entry in entries]))
            prada_auc = float(np.mean([roc_auc_score(entry["y"], entry["raw_prada"]) for entry in entries]))
            archived = results["seeds"][str(seed)][name]
            assert np.isclose(auroc, archived["CIGS_AUROC"])
            assert np.isclose(prada_auc, archived["PRADA_AUROC"])
            max_error = max(max_error, abs(auroc - archived["CIGS_AUROC"]))
            delta, interval = paired_boot_macro_fast(
                {str(index): (entry["y"], entry["curvature"], entry["raw_prada"])
                 for index, entry in enumerate(entries)}, n_boot=2000, seed=221000)
            assert np.isclose(delta, archived["delta"])
            assert np.allclose(interval, archived["CI95"])
            for entry in entries:
                assert np.isfinite(entry["curvature"]).all()
                assert np.isfinite(entry["raw_prada"]).all()
                counts += 1
    assert counts == 39
    report = {"score_arrays": counts, "max_AUROC_error": max_error,
              "paired_intervals_recomputed": 6, "passed": True}
    with open(os.path.join(OUT, "causal_information_gain_p1_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
