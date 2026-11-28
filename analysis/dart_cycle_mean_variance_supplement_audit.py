"""独立复算 P1 跨来源、跨 codec 与外部校准补充实验。"""

import json
import os
import sys

import numpy as np

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import dart_cycle_mean_variance_robustness as robustness  # noqa: E402
from analysis import dart_cycle_mean_variance_transfer as transfer  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402


def check_saved(saved, archived, n_real):
    tau = conformal_tau(saved["cal"])
    assert np.isclose(tau, saved["threshold"])
    assert np.isfinite(saved["test"]).all() and np.isfinite(saved["cal"]).all()
    recomputed = robustness.base.c2i.metric(saved["y"], saved["test"], n_real, tau)
    for key in ("AUROC", "AP", "FPR", "TPR@0.1%FPR", "TPR@1%FPR", "TPR@5%FPR", "TPR@10%FPR"):
        assert np.isclose(recomputed[key], archived[key])
    return abs(recomputed["AUROC"] - archived["AUROC"])


def audit_robustness():
    with open(os.path.join(robustness.OUT, "dart_cycle_mean_variance_robustness.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for seed in robustness.SEEDS:
        for codec in robustness.base.CODECS:
            for method in robustness.p1.METHODS:
                for generator in robustness.base.c2i.FAKE_GENS:
                    saved = np.load(robustness.score_path(codec, seed, method, generator))
                    archived = results["seeds"][str(seed)]["codecs"][codec][method]["per_generator"][generator]
                    max_error = max(max_error, check_saved(saved, archived, int((saved["y"] == 0).sum())))
                    counts += 1
        for method in robustness.p1.METHODS:
            saved = np.load(robustness.external_path(seed, method))
            archived = results["seeds"][str(seed)]["external"][method]
            external, cal_idx, test_idx = saved["external"], saved["ext_cal_idx"], saved["ext_test_idx"]
            assert len(np.intersect1d(cal_idx, test_idx)) == 0
            assert np.isclose(conformal_tau(saved["cal"]), saved["threshold"])
            assert np.isclose(conformal_tau(external[cal_idx]), saved["external_threshold"])
            assert np.isclose((external > saved["threshold"]).mean(), archived["original_FPR_all300"])
            recal_fpr = (external[test_idx] > saved["external_threshold"]).mean()
            assert np.isclose(recal_fpr, archived["recalibrated_FPR_test150"])
    recomputed = robustness.summarize(results)
    assert results["replication_max_score_error_M1_original"] < 1e-6
    for codec in robustness.base.CODECS:
        for method in robustness.p1.METHODS:
            assert np.isclose(recomputed["codecs"][codec][method]["mean"],
                              results["summary"]["codecs"][codec][method]["mean"])
    return {"scores": counts, "max_AUROC_error": max_error, "external_splits_checked": True,
            "summary_recomputed": True, "passed": True}


def audit_transfer():
    with open(os.path.join(transfer.OUT, "dart_cycle_mean_variance_transfer.json")) as f:
        results = json.load(f)
    counts, max_error = 0, 0.0
    for condition in transfer.CONDITIONS:
        for target in transfer.external.TARGETS:
            for eval_source in transfer.validation.eval_sources(condition, target):
                for seed in transfer.SEEDS:
                    for method in transfer.p1.METHODS:
                        saved = np.load(transfer.score_path(condition, target, eval_source, seed, method))
                        archived = results["folds"][f"{condition}::{target}::{eval_source}"]["seeds"][str(seed)][method]
                        max_error = max(max_error, check_saved(saved, archived, 300))
                        counts += 1
    recomputed = transfer.summarize(results)
    for condition in transfer.CONDITIONS:
        for eval_source in results["summary"][condition]:
            for method in transfer.p1.METHODS:
                assert np.isclose(recomputed[condition][eval_source][method]["mean"],
                                  results["summary"][condition][eval_source][method]["mean"])
    return {"scores": counts, "max_AUROC_error": max_error,
            "summary_recomputed": True, "passed": True}


def main():
    report = {"robustness": audit_robustness(), "transfer": audit_transfer()}
    with open(os.path.join(PROJ, "outputs", "dart_cycle_mean_variance_supplement_audit.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
