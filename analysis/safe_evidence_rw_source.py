"""SAFE-RW：仅用非目标 DARG 源生成器学习稳健 log-wealth 权重。"""

import json
import os
import sys

import numpy as np
import torch

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_semantic_provenance as acdd  # noqa: E402
from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import cycle_arf_val_univfd as univfd  # noqa: E402
from analysis import dou_official as dou  # noqa: E402
from analysis import qs_sensitivity as sensitivity  # noqa: E402
from analysis.safe_evidence import conformal_evalues, upper_tail_pvalues  # noqa: E402
from analysis.safe_wealth import log_wealth_generalization_radius, robust_wealth_weight  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "safe_evidence_rw")
SEEDS = protocol.SEEDS


def qs_source_scores(seed):
    clip = np.load(univfd.FEATURES)
    real_packed = {model: protocol.pack("arf_val_real", model) for model in protocol.UNKNOWN_BANK}
    fake_packed = {model: protocol.pack("arf_val_fake", model) for model in protocol.UNKNOWN_BANK}
    darg_packed = {generator: {model: protocol.c2i.pack(generator, model)
                               for model in protocol.UNKNOWN_BANK} for generator in univfd.TRAIN_GENS}
    ref_idx, select_idx, cal_idx, _ = protocol.external_split(seed)
    train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
    provenance = dict(np.load(acdd.provenance_path(seed))) if os.path.exists(acdd.provenance_path(seed)) \
        else acdd.build_provenance(seed, real_packed, fake_packed, darg_packed)[0]
    semantic_train_x = [clip["arf_val_real"][ref_idx]]
    semantic_train_y = [np.zeros(len(ref_idx), dtype=np.float32)]
    prov_train = [acdd.stack_provenance(provenance, "arf_val_real", ref_idx)]
    semantic_val_x = [clip["arf_val_real"][select_idx]]
    semantic_val_y = [np.zeros(len(select_idx), dtype=np.float32)]
    prov_val = [acdd.stack_provenance(provenance, "arf_val_real", select_idx)]
    for generator in univfd.TRAIN_GENS:
        semantic_train_x.append(clip[generator][train_idx])
        semantic_train_y.append(np.ones(len(train_idx), dtype=np.float32))
        prov_train.append(acdd.stack_provenance(provenance, generator, train_idx))
        semantic_val_x.append(clip[generator][val_idx])
        semantic_val_y.append(np.ones(len(val_idx), dtype=np.float32))
        prov_val.append(acdd.stack_provenance(provenance, generator, val_idx))
    semantic_train_x = torch.tensor(np.concatenate(semantic_train_x), dtype=torch.float32)
    semantic_train_y = torch.tensor(np.concatenate(semantic_train_y), dtype=torch.float32)
    prov_train = torch.tensor(np.concatenate(prov_train), dtype=torch.float32)
    semantic_val_x = torch.tensor(np.concatenate(semantic_val_x), dtype=torch.float32)
    semantic_val_y = np.concatenate(semantic_val_y)
    prov_val = torch.tensor(np.concatenate(prov_val), dtype=torch.float32)
    torch.manual_seed(seed)
    semantic_head, _ = univfd.train_linear(semantic_train_x.numpy(), semantic_train_y,
                                           (semantic_val_x.numpy(), semantic_val_y), seed,
                                           device=torch.device("cpu"))
    adapter, _ = acdd.train_adapter(semantic_head, semantic_train_x, prov_train, semantic_train_y,
                                    semantic_val_x, prov_val, semantic_val_y, seed, True)
    real_tensor = torch.tensor(clip["arf_val_real"], dtype=torch.float32)
    real_prov = acdd.stack_provenance(provenance, "arf_val_real", np.arange(protocol.N_REAL))
    anchor_scale = acdd.validation_logit(semantic_head, None, semantic_val_x[:protocol.N_SELECT],
                                         prov_val[:protocol.N_SELECT]).std().item()
    correction_scale, _, _ = acdd.quantile_calibration_scale(
        semantic_head, adapter, real_tensor[cal_idx], real_prov[cal_idx],
        threshold=0.5, alpha=0.05, beta=0.05, anchor_scale=anchor_scale)
    real_all = acdd.validation_logit_scaled(
        semantic_head, adapter, real_tensor, real_prov, correction_scale).sigmoid().numpy()
    cal = real_all[cal_idx]
    archived_cal = np.load(sensitivity.score_path("alpha_0.05", seed))["cal"]
    assert np.allclose(cal, archived_cal)
    output, source_indices = {}, np.concatenate([train_idx, val_idx])
    for generator in univfd.TRAIN_GENS:
        features = torch.tensor(clip[generator][source_indices], dtype=torch.float32)
        prov = acdd.stack_provenance(provenance, generator, source_indices)
        output[generator] = acdd.validation_logit_scaled(
            semantic_head, adapter, features, prov, correction_scale).sigmoid().numpy()
    return cal, output, source_indices


def main():
    os.makedirs(OUT, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, transform = dou.build_model(device)
    paths = univfd.training_paths()
    dou_scores = {generator: dou.scores_or_extract(
        model, paths[generator], transform, "safe_rw_source", generator, SEEDS, device)
        for generator in univfd.TRAIN_GENS}
    results = {"config": {
        "seeds": SEEDS, "source_generators": univfd.TRAIN_GENS,
        "protocol": "non-target DARG train100+val50 per generator; original real calibration; maximize worst-source mean log wealth on fixed 0.01 grid; ties toward equal weights; no ARF target fake used",
        "generalization": "bounded-log-wealth Hoeffding radius over 101 weights and 3 generators at delta=0.05; descriptive, not an AUROC bound",
    }, "seeds": {}}
    for seed in SEEDS:
        qs_cal, qs_scores, source_indices = qs_source_scores(seed)
        _, _, cal_idx, _ = protocol.external_split(seed)
        dou_cal = np.load(dou.score_path("main", "arf_val_real", seed))[:protocol.N_REAL][cal_idx]
        source_evalues = []
        for generator in univfd.TRAIN_GENS:
            dou_fake = dou_scores[generator][seed][source_indices]
            p_dou = upper_tail_pvalues(dou_cal, dou_fake)
            p_qs = upper_tail_pvalues(qs_cal, qs_scores[generator])
            source_evalues.append([conformal_evalues(p_dou), conformal_evalues(p_qs)])
        evalues = np.stack(source_evalues, axis=1)
        learned = robust_wealth_weight(evalues)
        learned["log_wealth_generalization_radius"] = log_wealth_generalization_radius(
            evalues.shape[-1], len(qs_cal))
        results["seeds"][str(seed)] = learned
        np.savez(os.path.join(OUT, f"source_seed{seed}.npz"), evalues=evalues,
                 source_indices=source_indices, dou_cal=dou_cal, qs_cal=qs_cal,
                 **{key: np.asarray(value) for key, value in learned.items()})
        print(f"seed={seed} {learned}", flush=True)
    with open(os.path.join(OUT, "safe_evidence_rw_source.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["seeds"], indent=2), flush=True)


if __name__ == "__main__":
    main()
