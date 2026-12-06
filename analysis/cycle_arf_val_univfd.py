"""ARF validation 上 known/unknown-family UnivFD 线性 probing 对照。"""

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

from analysis import cycle_arf_val_protocol as protocol  # noqa: E402
from analysis import dart_cycle_external_p3 as gpu_protocol  # noqa: E402
from analysis.carf_p0 import conformal_tau  # noqa: E402
from analysis.dart_c2i_p0 import metric, wilson_interval  # noqa: E402
from models.backbones import build_backbone  # noqa: E402

OUT = os.path.join(PROJ, "outputs", "cycle_arf_val_univfd")
FEATURES = os.path.join(OUT, "features.npz")
TRAIN_GENS = ("var_d16", "rar_b", "hmar_d16")
METHODS = ("univfd_unknown_darg",)
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class Images(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        from PIL import Image
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def training_paths():
    output = {}
    for dataset in TRAIN_GENS:
        image_folder = ImageFolder(os.path.join(protocol.c2i.DATA_ROOT, dataset))
        selected = protocol.c2i.selected_indices(len(image_folder), dataset)
        output[dataset] = [image_folder.samples[i][0] for i in selected]
    return output


@torch.inference_mode()
def extract_features():
    os.makedirs(OUT, exist_ok=True)
    if "DART_UNIVFD_GPU" in os.environ:
        os.environ["DART_P3_GPU"] = os.environ["DART_UNIVFD_GPU"]
        gpu_protocol.acquire_gpu()
    else:
        protocol.c2i.acquire_gpu()
    device = torch.device("cuda:0")
    backbone, _ = build_backbone("clip_vit_l14")
    backbone.eval().to(device)
    transform = T.Compose([
        T.Resize(224), T.CenterCrop(224), T.ToTensor(),
        T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])
    paths = training_paths()
    external, _ = protocol.source_data()
    paths.update(external)
    output = {}
    for name, dataset_paths in paths.items():
        loader = DataLoader(Images(dataset_paths, transform), batch_size=64,
                            num_workers=4, pin_memory=True)
        values = []
        for images in loader:
            values.append(backbone(images.to(device)).float().cpu().numpy())
        output[name] = np.concatenate(values)
        print(f"UnivFD features {name}: {output[name].shape}", flush=True)
    np.savez(FEATURES, **output)


def train_linear(features, labels, validation, seed, device=None):
    rng = np.random.RandomState(seed)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    val_x = torch.tensor(validation[0], dtype=torch.float32)
    val_y = np.asarray(validation[1])
    device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x, y, val_x = x.to(device), y.to(device), val_x.to(device)
    head = torch.nn.Linear(x.shape[1], 1).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.0)
    criterion = torch.nn.BCEWithLogitsLoss()
    best_state, best_ap = None, -np.inf
    for _ in range(5):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            indices = torch.tensor(order[start:start + 64], device=device)
            optimizer.zero_grad()
            loss = criterion(head(x[indices]).squeeze(-1), y[indices])
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            scores = head(val_x).squeeze(-1).cpu().numpy()
        ap = average_precision_score(val_y, scores)
        if ap > best_ap:
            best_ap = ap
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval().to(device), best_ap


def evaluate():
    features = np.load(FEATURES)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    real_tensor = torch.tensor(features["arf_val_real"], dtype=torch.float32, device=device)
    fake_tensor = torch.tensor(features["arf_val_fake"], dtype=torch.float32, device=device)
    results = {"config": {
        "seeds": protocol.SEEDS, "train_generators_excluded": TRAIN_GENS,
        "unknown": "ARF validation real reference/selection + DARG non-LlamaGen fake linear probing",
        "preprocessing": "frozen CLIP ViT-L/14, linear head; same external reference/selection/calibration/test",
        "note": "local ARF-trained known-family checkpoint is not used",
        "example": True,
    }, "seeds": {}}
    for seed in protocol.SEEDS:
        ref_idx, select_idx, cal_idx, test_idx = protocol.external_split(seed)
        train_idx, val_idx, _ = protocol.c2i.fake_split(seed)
        train_x = [features["arf_val_real"][ref_idx]]
        train_y = [np.zeros(len(ref_idx))]
        val_x = [features["arf_val_real"][select_idx]]
        val_y = [np.zeros(len(select_idx))]
        for generator in TRAIN_GENS:
            train_x.append(features[generator][train_idx])
            train_y.append(np.ones(len(train_idx)))
            val_x.append(features[generator][val_idx])
            val_y.append(np.ones(len(val_idx)))
        head, best_ap = train_linear(
            np.concatenate(train_x), np.concatenate(train_y),
            (np.concatenate(val_x), np.concatenate(val_y)), seed)
        unknown_real = head(real_tensor).squeeze(-1).sigmoid().detach().cpu().numpy()
        unknown_fake = head(fake_tensor).squeeze(-1).sigmoid().detach().cpu().numpy()
        fake_idx = np.arange(protocol.N_FAKE)
        seed_result = {"validation_AP": best_ap}
        for method, real_all, fake_all in (("univfd_unknown_darg", unknown_real, unknown_fake),):
            cal, real, fake = real_all[cal_idx], real_all[test_idx], fake_all[fake_idx]
            tau = conformal_tau(cal)
            y = np.array([0] * len(real) + [1] * len(fake))
            scores = np.concatenate([real, fake])
            seed_result[method] = metric(y, scores, len(real), tau)
            fp, fn = int((real > tau).sum()), int((fake <= tau).sum())
            seed_result[method].update({
                "FPR_one_sided_95_upper": wilson_interval(fp, len(real), z=1.6448536269514722)[1],
                "false_negatives": fn, "TPR_at_external_threshold": 1 - fn / len(fake),
            })
            np.savez(os.path.join(OUT, f"scores_{method}_seed{seed}.npz"),
                     y=y, test=scores, cal=cal, threshold=tau,
                     external_cal_idx=cal_idx, external_test_idx=test_idx)
        results["seeds"][str(seed)] = seed_result
        print(f"UnivFD seed={seed} valAP={best_ap:.4f} "
              f"unknown={seed_result['univfd_unknown_darg']['AUROC']:.4f}", flush=True)
    results["summary"] = summarize(results)
    with open(os.path.join(OUT, "cycle_arf_val_univfd.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["summary"], indent=2), flush=True)


def summarize(results):
    summary = {}
    for method in METHODS:
        aucs, fprs, uppers = [], [], []
        tprs = {level: [] for level in ("0.1", "1", "5")}
        for seed in protocol.SEEDS:
            entry = results["seeds"][str(seed)][method]
            aucs.append(entry["AUROC"])
            fprs.append(entry["FPR"])
            uppers.append(entry["FPR_one_sided_95_upper"])
            for level in tprs:
                tprs[level].append(entry[f"TPR@{level}%FPR"])
        summary[method] = {
            "AUROC_per_seed": aucs, "mean": float(np.mean(aucs)),
            "std": float(np.std(aucs, ddof=1)), "FPR_range": [min(fprs), max(fprs)],
            "worst_FPR_one_sided_95_upper": max(uppers),
            **{f"TPR@{level}%FPR": float(np.mean(values)) for level, values in tprs.items()},
        }
    return summary


def main():
    os.makedirs(OUT, exist_ok=True)
    stage = os.environ.get("DART_UNIVFD_STAGE", "evaluate")
    if stage == "features":
        extract_features()
    elif stage == "evaluate":
        evaluate()
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    main()
