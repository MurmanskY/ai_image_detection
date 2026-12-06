"""P0：反事实条件响应谱（CCRS）与单类别 PRADA 对照。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import scale_p0 as prada  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "counterfactual_condition_p0")
MODELS = tuple(os.environ.get("CCRS_MODELS", "var_d20,var_d30,rar_l").split(","))
CONDITIONS = (0, 100, 200, 300, 400, 500, 600, 700)
N = int(os.environ.get("CCRS_N", "64"))
BATCH = int(os.environ.get("CCRS_BATCH", "4"))


@torch.inference_mode()
def extract(model_name, paths, true_conditions):
    model = protocol.c2i.load_model_wrapper(model_name)
    dataset = protocol.ConditionalImages(paths, true_conditions, model.transform)
    loader = DataLoader(dataset, batch_size=BATCH, num_workers=4, pin_memory=True)
    responses = []
    true_cond, true_uncond = [], []
    for images, condition in loader:
        images = images.to(model.device, non_blocking=True)
        condition = condition.to(model.device, non_blocking=True)
        tokens = model.get_gt_idx(image_B3HW=images)["gt_idx_BL"]
        per_condition = []
        for condition_value in CONDITIONS:
            counterfactual = torch.full((len(images),), condition_value, dtype=torch.long, device=model.device)
            logits = model.get_logits(gt_idx_BL=tokens, condition_B=counterfactual)
            llh = model.get_gt_llh(logits_BLX=logits, gt_idx_BL=tokens)
            per_condition.append((llh["cond_gt_llh_BL"].cpu() - llh["uncond_gt_llh_BL"].cpu()).mean(dim=1).numpy())
        logits = model.get_logits(gt_idx_BL=tokens, condition_B=condition)
        llh = model.get_gt_llh(logits_BLX=logits, gt_idx_BL=tokens)
        true_cond.append(llh["cond_gt_llh_BL"].cpu().numpy())
        true_uncond.append(llh["uncond_gt_llh_BL"].cpu().numpy())
        responses.append(np.stack(per_condition, axis=1))
    responses = np.concatenate(responses, axis=0)
    cond = np.concatenate(true_cond)
    uncond = np.concatenate(true_uncond)
    output = {
        "std": responses.std(axis=1),
        "range": responses.max(axis=1) - responses.min(axis=1),
        "raw_prada": prada.prada_score({
            "cond_gt_llh_BL": torch.tensor(cond), "uncond_gt_llh_BL": torch.tensor(uncond),
            "scale_lengths": getattr(model, "scale_lengths", None)}, model_name),
        "responses": responses,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return output


def main():
    os.makedirs(OUT, exist_ok=True)
    manifest = protocol.prepare()
    rng = np.random.RandomState(20261203)
    paths, conditions = {}, {}
    for dataset, total in (("arf_val_real", protocol.N_REAL), ("arf_val_fake", protocol.N_FAKE)):
        indices = np.sort(rng.choice(total, N, replace=False))
        rows = [manifest[dataset][index] for index in indices]
        paths[dataset] = [os.path.join(protocol.PROJ, row["path"]) for row in rows]
        conditions[dataset] = np.asarray([row["condition"] for row in rows])
    output = {"config": {"models": MODELS, "conditions": CONDITIONS, "n_per_class": N,
                         "protocol": "strict LlamaGen exclusion; same images and counterfactual conditions"}, "models": {}}
    for model in MODELS:
        values = {dataset: extract(model, paths[dataset], conditions[dataset]) for dataset in protocol.DATASETS}
        record = {}
        for metric_name in ("std", "range", "raw_prada"):
            scores = np.concatenate([values["arf_val_real"][metric_name], values["arf_val_fake"][metric_name]])
            y = np.array([0] * N + [1] * N)
            record[f"{metric_name}_AUROC"] = float(roc_auc_score(y, scores))
        output["models"][model] = record
        np.savez(os.path.join(OUT, f"{model}.npz"), **values)
        print(model, record, flush=True)
    with open(os.path.join(OUT, "counterfactual_condition_p0.json"), "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
