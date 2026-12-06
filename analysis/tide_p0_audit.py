"""独立复核 TIDE P0 的分数、AUROC、配对区间和数据隔离。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "tide_p0")
SEEDS = (0, 1, 2)


def main():
    archived = json.load(open(os.path.join(OUT, "tide_p0.json")))
    max_auroc_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for seed in SEEDS:
        tide_data = np.load(os.path.join(OUT, f"scores_TIDE_seed{seed}.npz"))
        static_data = np.load(os.path.join(OUT, f"scores_static_seed{seed}.npz"))
        y = tide_data["y"]
        assert np.array_equal(y, static_data["y"])
        ref, select, cal, test = protocol.external_split(seed)
        assert not np.intersect1d(ref, test).size and not np.intersect1d(select, test).size
        assert not np.intersect1d(ref, select).size
        train_fake, val_fake, test_fake = protocol.c2i.fake_split(seed)
        assert not np.intersect1d(train_fake, val_fake).size
        assert not np.intersect1d(train_fake, test_fake).size
        assert not np.intersect1d(val_fake, test_fake).size
        scores = {"TIDE": tide_data["test"], "static": static_data["test"],
                  "QS": np.load(sensitivity.score_path("alpha_0.05", seed))["test"],
                  "DoU": np.load(os.path.join(dou.OUT, "main", f"evaluation_seed{seed}.npz"))["test"]}
        for method, values in scores.items():
            assert np.array_equal(np.load(sensitivity.score_path("alpha_0.05", seed))["y"], y)
            auroc = float(roc_auc_score(y, values))
            expected = archived["seeds"][str(seed)][method]["AUROC"]
            assert np.isclose(auroc, expected)
            max_auroc_error = max(max_auroc_error, abs(auroc - expected))
        for baseline, offset in (("static", 351000), ("PRADA", 352000)):
            baseline_score = scores["static"] if baseline == "static" else np.load(
                os.path.join(OUT, f"scores_PRADA_seed{seed}.npz"))["test"]
            delta, interval = paired_boot_macro_fast(
                {"LlamaGen": (y, scores["TIDE"], baseline_score)}, n_boot=2000, seed=offset + seed)
            expected = archived["seeds"][str(seed)][f"TIDE_minus_{baseline}"]
            assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
            max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
            interval_count += 1
        archive_count += 2
    for method in ("TIDE", "static", "PRADA", "cond_llh", "QS", "DoU"):
        mean = float(np.mean([archived["seeds"][str(seed)][method]["AUROC"] for seed in SEEDS]))
        assert np.isclose(mean, archived["summary"][method])
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "split_isolation_passed": True, "max_AUROC_error": max_auroc_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "tide_p0_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
