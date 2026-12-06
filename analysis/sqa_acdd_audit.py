"""独立复核 SQA-ACDD 的源证书、回退分数、AUROC 与配对区间。"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis.paired_bootstrap import paired_boot_macro_fast  # noqa: E402
from analysis.sqa_certificate import adaptation_certified  # noqa: E402

OUT = os.environ.get("SQA_OUT", os.path.join(PROJ, "outputs", "sqa_acdd"))
SEEDS = protocol.SEEDS


def main():
    archived = json.load(open(os.path.join(OUT, "sqa_acdd.json")))
    max_auroc_error = max_ucb_error = max_delta_error = 0.0
    archive_count = interval_count = 0
    for seed in SEEDS:
        data = np.load(os.path.join(OUT, f"scores_seed{seed}.npz"))
        ref, select, cal, test = protocol.external_split(seed)
        assert len(cal) == 3000 and len(test) == 2500
        assert not np.intersect1d(ref, select).size and not np.intersect1d(ref, cal).size
        assert not np.intersect1d(select, cal).size and not np.intersect1d(cal, test).size
        train_fake, val_fake, source_fake = protocol.c2i.fake_split(seed)
        assert not np.intersect1d(train_fake, val_fake).size
        assert not np.intersect1d(train_fake, source_fake).size
        assert not np.intersect1d(val_fake, source_fake).size
        certificate_inputs = [(data["source_real_diff"], data[f"source_fake_{generator}"])
                              for generator in univfd.TRAIN_GENS]
        certified, rows = adaptation_certified(certificate_inputs)
        expected_rows = archived["seeds"][str(seed)]["certificate"]
        assert certified == archived["seeds"][str(seed)]["certified"]
        for row, expected in zip(rows, expected_rows):
            assert np.isclose(row["UCB"], expected["UCB"])
            max_ucb_error = max(max_ucb_error, abs(row["UCB"] - expected["UCB"]))
        expected_sqa = data["QS"] if certified else data["semantic"]
        assert np.array_equal(data["SQA"], expected_sqa)
        y = data["y"]
        for method in ("semantic", "QS", "SQA"):
            auroc = float(roc_auc_score(y, data[method]))
            expected = archived["seeds"][str(seed)][method]["AUROC"]
            assert np.isclose(auroc, expected)
            max_auroc_error = max(max_auroc_error, abs(auroc - expected))
        for baseline, offset in (("QS", 371000), ("semantic", 372000)):
            delta, interval = paired_boot_macro_fast(
                {"LlamaGen": (y, data["SQA"], data[baseline])}, n_boot=2000, seed=offset + seed)
            expected = archived["seeds"][str(seed)][f"SQA_minus_{baseline}"]
            assert np.isclose(delta, expected["delta"]) and np.allclose(interval, expected["CI95"])
            max_delta_error = max(max_delta_error, abs(delta - expected["delta"]))
            interval_count += 1
        archive_count += 1
    for method in ("semantic", "QS", "SQA"):
        mean = float(np.mean([archived["seeds"][str(seed)][method]["AUROC"] for seed in SEEDS]))
        assert np.isclose(mean, archived["summary"][method]["mean"])
    decision = archived["decision"]
    go = bool(decision["mean_SQA_minus_QS"] >= -0.005
              and decision["mean_SQA_minus_semantic"] >= 0.005
              and decision["positive_semantic_CI_seeds"] >= 4)
    assert go == decision["GO"]
    report = {"score_archives": archive_count, "paired_intervals_recomputed": interval_count,
              "source_certificates_recomputed": archive_count * 3, "split_isolation_passed": True,
              "max_AUROC_error": max_auroc_error, "max_UCB_error": max_ucb_error,
              "max_delta_error": max_delta_error, "passed": True}
    with open(os.path.join(OUT, "sqa_acdd_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
