"""D³QE 在与 QS 完全相同的未知家族协议下重新训练和评估。"""

import gc
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.datasets import ImageFolder

PROJ = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJ)

from analysis import coverage_dropout_external_families as experiment  # noqa: E402
from analysis import cycle_arf_val_baselines as baseline_protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "d3qe_large_budget" if os.environ.get("D3QE_LARGE_FAKE") else "d3qe_unknown_families")
TARGETS = experiment.TARGETS
TRAIN_BY_TARGET = experiment.TRAIN_BY_TARGET
SEEDS = experiment.SEEDS


class LabeledImages(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


def score_path(target, seed):
    return os.path.join(OUT, f"scores_{target}_seed{seed}.npz")


def build_model():
    sys.path.insert(0, os.path.join(PROJ, "third_party", "D3QE"))
    from networks.D3QE import D3QE

    model = D3QE(os.path.join(PROJ, "pretrained", "vq_ds16_c2i.pt"))
    return model.cuda().eval()


def train_model(model, train_set, val_set, seed):
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(train_set, batch_size=16, shuffle=True, num_workers=4,
                        generator=generator, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=32, shuffle=False, num_workers=4)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=8e-5, weight_decay=0.01)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_state, best_ap = None, -np.inf
    for _ in range(int(os.environ.get("D3QE_EPOCHS", "5"))):
        model.train()
        for images, labels in loader:
            images = images.cuda(non_blocking=True)
            optimizer.zero_grad()
            logits = model(images, labels).squeeze(-1)
            loss = criterion(logits, labels.float().cuda())
            loss.backward()
            optimizer.step()
        model.eval()
        scores, labels_all = [], []
        with torch.inference_mode():
            for images, labels in val_loader:
                scores.append(model(images.cuda()).sigmoid().squeeze(-1).cpu().numpy())
                labels_all.append(labels.numpy())
        ap = average_precision_score(np.concatenate(labels_all), np.concatenate(scores))
        if ap > best_ap:
            best_ap = ap
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        print(f"  epoch val AP={ap:.5f}", flush=True)
    model.load_state_dict(best_state)
    return model.eval(), best_ap


@torch.inference_mode()
def predict(model, dataset):
    loader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)
    output = []
    for images, _ in loader:
        output.append(model(images.cuda()).sigmoid().squeeze(-1).cpu().numpy())
    return np.concatenate(output)


def evaluate_target(target, seed):
    ref_idx, select_idx, _, _, _, _, _ = experiment.conditions.c2i.fixed_test_split(seed)
    external_perm = np.random.RandomState(7000 + seed).permutation(1000)
    cal_idx, test_idx = external_perm[:500], external_perm[500:]
    train_idx, val_idx, _ = experiment.conditions.c2i.fake_split(seed)
    if os.environ.get("D3QE_LARGE_FAKE"):
        train_idx = np.arange(int(os.environ["D3QE_LARGE_FAKE"]))
    paths = experiment.training_paths()
    if os.environ.get("D3QE_LARGE_FAKE"):
        for generator in TRAIN_BY_TARGET[target]:
            dataset = ImageFolder(os.path.join(experiment.protocol.c2i.DATA_ROOT, generator))
            paths[generator] = [sample[0] for sample in dataset.samples]
    transform = T.Compose([
        T.RandomResizedCrop(256, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
        T.ToTensor(), T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    eval_transform = T.Compose([
        T.Resize(256), T.CenterCrop(256), T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    train_paths = [paths["ImageNet_real"][i] for i in ref_idx]
    train_labels = [0] * len(ref_idx)
    val_paths = [paths["ImageNet_real"][i] for i in select_idx]
    val_labels = [0] * len(select_idx)
    for generator in TRAIN_BY_TARGET[target]:
        train_paths.extend(paths[generator][i] for i in train_idx)
        train_labels.extend([1] * len(train_idx))
        val_paths.extend(paths[generator][i] for i in val_idx)
        val_labels.extend([1] * len(val_idx))
    model = build_model()
    model, best_ap = train_model(
        model, LabeledImages(train_paths, train_labels, transform),
        LabeledImages(val_paths, val_labels, eval_transform), seed)
    real = predict(model, LabeledImages(paths["ImageNet_real"], [0] * 1000, eval_transform))
    fake = predict(model, LabeledImages(paths[target], [1] * 300, eval_transform))
    cal, real_test = real[cal_idx], real[test_idx]
    tau = conformal_tau(cal)
    y = np.array([0] * len(real_test) + [1] * len(fake))
    scores = np.concatenate([real_test, fake])
    result = metric(y, scores, len(real_test), tau)
    fp, fn = int((real_test > tau).sum()), int((fake <= tau).sum())
    result.update({
        "FPR_one_sided_95_upper": wilson_interval(fp, len(real_test), z=1.6448536269514722)[1],
        "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
        "validation_AP": best_ap,
    })
    np.savez(score_path(target, seed), y=y, test=scores, cal=cal, threshold=tau,
             external_cal_idx=cal_idx, external_test_idx=test_idx)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def summarize(results):
    aucs, fprs, uppers = [], [], []
    tprs = {level: [] for level in ("0.1", "1", "5")}
    seeds = tuple(int(seed) for seed in results["seeds"])
    available_targets = tuple(results["seeds"][str(seeds[0])].keys())
    per_target = {target: [] for target in available_targets}
    for seed in seeds:
        entries = [results["seeds"][str(seed)][target] for target in available_targets]
        aucs.append(float(np.mean([entry["AUROC"] for entry in entries])))
        for target, entry in zip(available_targets, entries):
            per_target[target].append(entry["AUROC"])
        fprs.extend(entry["FPR"] for entry in entries)
        uppers.extend(entry["FPR_one_sided_95_upper"] for entry in entries)
        for level in tprs:
            tprs[level].extend(entry[f"TPR@{level}%FPR"] for entry in entries)
    return {
        "macro_AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
        "std": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else 0.0,
        "per_target_mean_AUROC": {target: float(np.mean(values))
                                  for target, values in per_target.items()},
        "FPR_range": [min(fprs), max(fprs)], "worst_FPR_one_sided_95_upper": max(uppers),
        **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    targets = tuple(os.environ.get("D3QE_TARGETS", ",".join(TARGETS)).split(","))
    seeds = tuple(int(x) for x in os.environ.get("D3QE_SEEDS", ",".join(map(str, SEEDS))).split(","))
    epochs = int(os.environ.get("D3QE_EPOCHS", "5"))
    large_fake = int(os.environ.get("D3QE_LARGE_FAKE", "0"))
    results = {"config": {
        "seeds": seeds, "targets": targets, "train_by_target": {target: TRAIN_BY_TARGET[target] for target in targets},
        "protocol": "same real reference/selection/calibration/test and fake splits as QS-ACDD; no official D3QE detector head loaded",
        "training": f"pretrained VQ/CLIP backbone; {epochs} epochs; AdamW lr8e-5 weight decay.01; validation AP checkpoint; fake per non-target generator={large_fake or 'protocol default'}",
        "note": "explicit adaptation budget; not equivalent to official full D3QE pretraining",
        "example": True,
    }, "seeds": {}}
    for seed in seeds:
        seed_result = {}
        for target in targets:
            seed_result[target] = evaluate_target(target, seed)
            print(f"D3QE seed={seed} target={target} AUROC={seed_result[target]['AUROC']:.4f}", flush=True)
        results["seeds"][str(seed)] = seed_result
        with open(os.path.join(OUT, "d3qe_unknown_families_partial.json"), "w") as f:
            json.dump(results, f, indent=2)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "d3qe_unknown_families.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
