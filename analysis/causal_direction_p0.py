"""P0：自回归方向性似然不对称（CDLA）与原 PRADA 对照。"""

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

OUT = os.path.join(PROJ, "outputs", "causal_direction_p0")
MODELS = tuple(os.environ.get("CDLA_MODELS", "var_d20,var_d30,rar_l").split(","))
N = int(os.environ.get("CDLA_N", "64"))
SEED = int(os.environ.get("CDLA_SEED", "0"))
BATCH = int(os.environ.get("CDLA_BATCH", "4"))


@torch.inference_mode()
def extract(model_name, paths, conditions):
    model = protocol.c2i.load_model_wrapper(model_name)
    dataset = protocol.ConditionalImages(paths, conditions, model.transform)
    loader = DataLoader(dataset, batch_size=BATCH, num_workers=4, pin_memory=True)
    output = {}
    for direction in ("forward", "backward"):
        rows = []
        for images, condition in loader:
            images = images.to(model.device, non_blocking=True)
            condition = condition.to(model.device, non_blocking=True)
            tokens = model.get_gt_idx(image_B3HW=images)["gt_idx_BL"]
            if direction == "backward":
                tokens = torch.flip(tokens, dims=[1])
            logits = model.get_logits(gt_idx_BL=tokens, condition_B=condition)
            llh = model.get_gt_llh(logits_BLX=logits, gt_idx_BL=tokens)
            rows.append((llh["cond_gt_llh_BL"].cpu(), llh["uncond_gt_llh_BL"].cpu()))
        output[direction] = (torch.cat([row[0] for row in rows]).numpy(),
                             torch.cat([row[1] for row in rows]).numpy())
    output["directional"] = ((output["forward"][0] - output["forward"][1]).mean(axis=1)
                             - (output["backward"][0] - output["backward"][1]).mean(axis=1))
    output["raw_prada"] = prada.prada_score({
        "cond_gt_llh_BL": torch.tensor(output["forward"][0]),
        "uncond_gt_llh_BL": torch.tensor(output["forward"][1]),
        "scale_lengths": getattr(model, "scale_lengths", None)}, model_name)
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
    output = {"config": {"models": MODELS, "n_per_class": N, "seed": SEED,
                         "statistic": "mean(cond-uncond forward) - mean(cond-uncond backward); higher means fake",
                         "protocol": "strict LlamaGen target exclusion; same images and bank for CDLA and PRADA"}, "models": {}}
    for model in MODELS:
        scores = {}
        for dataset in protocol.DATASETS:
            result = extract(model, paths[dataset], conditions[dataset])
            scores[dataset] = result
        directional = np.concatenate([scores["arf_val_real"]["directional"], scores["arf_val_fake"]["directional"]])
        forward = np.concatenate([scores["arf_val_real"]["raw_prada"], scores["arf_val_fake"]["raw_prada"]])
        y = np.array([0] * N + [1] * N)
        record = {"CDLA_AUROC": float(roc_auc_score(y, directional)),
                  "PRADA_AUROC": float(roc_auc_score(y, forward))}
        output["models"][model] = record
        np.savez(os.path.join(OUT, f"{model}.npz"), y=y, directional=directional,
                 raw_prada=forward)
        print(model, record, flush=True)
    with open(os.path.join(OUT, "causal_direction_p0.json"), "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
