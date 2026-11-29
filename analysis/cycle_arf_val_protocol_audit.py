"""独立复算 ARF validation 的原始 LQ/LQc、PRADA 和大校准指标。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402


def main():
    with open(os.path.join(protocol.OUT, "cycle_arf_val_protocol.json")) as f:
        results = json.load(f)
    paths, conditions = protocol.source_data()
    assert {name: len(value) for name, value in paths.items()} == protocol.COUNTS
    for dataset in protocol.DATASETS:
        assert np.all((conditions[dataset] >= 0) & (conditions[dataset] < 1000))
    counts = {"scores": 0, "calibration_test_pairs": 0, "bank_exclusions": 0}
    max_error = 0.0
    for seed in protocol.SEEDS:
        for bank_mode, bank in (("bank_excluded", protocol.UNKNOWN_BANK),
                                ("full_reference_bank", tuple(protocol.c2i.MODELS))):
            for method in protocol.METHODS + ("prada",):
                saved = np.load(protocol.score_path(bank_mode, method, seed))
                archived = results["seeds"][str(seed)][bank_mode][method]
                assert len(saved["cal"]) == protocol.N_CAL and len(saved["test"]) == protocol.N_TEST_REAL + protocol.N_FAKE
                assert not np.intersect1d(saved["external_cal_idx"], saved["external_test_idx"]).size
                assert tuple(saved["models"]) == bank
                if bank_mode == "bank_excluded":
                    assert all(not model.startswith("llamagen") for model in saved["models"])
                    counts["bank_exclusions"] += 1
                tau = conformal_tau(saved["cal"])
                assert np.isclose(tau, saved["threshold"])
                recomputed = metric(saved["y"], saved["test"], protocol.N_TEST_REAL, tau)
                real, fake = saved["test"][:protocol.N_TEST_REAL], saved["test"][protocol.N_TEST_REAL:]
                fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
                recomputed.update({
                    "FPR_one_sided_95_upper": wilson_interval(fp, protocol.N_TEST_REAL, z=1.6448536269514722)[1],
                    "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / 1000,
                })
                for key, value in recomputed.items():
                    assert np.allclose(value, archived[key])
                max_error = max(max_error, abs(recomputed["AUROC"] - archived["AUROC"]))
                counts["scores"] += 1
                counts["calibration_test_pairs"] += 1
    recomputed = protocol.summarize(results)
    for bank_mode in recomputed:
        for method in protocol.METHODS + ("prada",):
            assert np.allclose(recomputed[bank_mode][method]["AUROC_per_seed"],
                               results["summary"][bank_mode][method]["AUROC_per_seed"])
            assert np.isclose(recomputed[bank_mode][method]["mean"],
                              results["summary"][bank_mode][method]["mean"])
    report = {"counts": counts, "max_AUROC_error": max_error,
              "local_ARF_checkpoint_used": False, "summary_recomputed": True, "passed": True}
    with open(os.path.join(protocol.OUT, "cycle_arf_val_protocol_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
