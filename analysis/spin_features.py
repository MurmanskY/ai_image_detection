"""Spatial semantic and AR-dynamics features for SPIN."""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from analysis import cycle_arf_val_protocol as protocol
from analysis import cycle_arf_val_univfd as univfd
from analysis import dou_official as dou


def ar_spatial_maps(features, grid=16):
    """Return N x grid x grid x 3 conditional/unconditional/quantization maps."""
    cond = features["cond_gt_llh_BL"].float()
    uncond = features["uncond_gt_llh_BL"].float()
    quant = features["quant_err"].float()
    n, length = cond.shape
    cond_maps, uncond_maps, quant_maps = [], [], []
    if "scale_lengths" in features:
        lengths = list(features["scale_lengths"])
        start = 0
        for scale_index, tokens in enumerate(lengths):
            side = int(round(tokens**0.5))
            assert side * side == tokens
            for source, target in ((cond, cond_maps), (uncond, uncond_maps)):
                spatial = source[:, start:start + tokens].reshape(n, 1, side, side)
                target.append(F.interpolate(spatial, size=(grid, grid), mode="bilinear", align_corners=False))
            q_scale = quant.reshape(n, len(lengths), -1)[:, scale_index].mean(dim=1)
            quant_maps.append(q_scale.view(n, 1, 1, 1).expand(n, 1, grid, grid))
            start += tokens
        assert start == length
        cond = torch.cat(cond_maps, dim=1).mean(dim=1)
        uncond = torch.cat(uncond_maps, dim=1).mean(dim=1)
        quant = torch.stack(quant_maps, dim=1).mean(dim=1).squeeze(1)
    else:
        side = int(round(length**0.5))
        assert side * side == length
        cond = cond.reshape(n, grid, grid)
        uncond = uncond.reshape(n, grid, grid)
        quant = quant.reshape(n, grid, grid)
    return torch.stack([cond, uncond, quant], dim=-1).numpy().astype(np.float16)


def dataset_paths(dataset):
    if dataset in protocol.DATASETS:
        manifest = protocol.prepare()
        return [os.path.join(protocol.PROJ, row["path"]) for row in manifest[dataset]]
    return univfd.training_paths()[dataset]


def feature_count(dataset):
    return len(dataset_paths(dataset))


def source_features(dataset, model):
    path = protocol.feature_path(dataset, model) if dataset in protocol.DATASETS else os.path.join(
        protocol.c2i.FEAT_DIR, f"dataset={dataset}_model={model}.pt")
    features = torch.load(path, map_location="cpu", weights_only=False)
    count = feature_count(dataset)
    return {key: value[:count] if torch.is_tensor(value) else value for key, value in features.items()}


@torch.inference_mode()
def extract_semantic(paths, output_path, device, batch_size=32):
    if os.path.exists(output_path):
        return np.load(output_path)
    method = dou.DoU({"checkpoint": "pretrained/DoU/best.pth", "amp": True})
    transform = method.get_transform(False)
    model = method.build_model().to(device).eval().model
    loader = DataLoader(univfd.Images(paths, transform), batch_size=batch_size,
                        num_workers=4, pin_memory=device.type == "cuda")
    rng = np.random.default_rng(20261205)
    projections = [torch.tensor(rng.normal(size=(1024, 8)), dtype=torch.float32, device=device) / np.sqrt(8)
                   for _ in range(4)]
    output = []
    for images in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            model.clip.encode_image(images)
        selected = np.linspace(0, len(model.hooks) - 1, 4).astype(int)
        layers = []
        for index, projection in zip(selected, projections):
            patches = model.hooks[index].output[1:].permute(1, 0, 2).float()
            patches = model.layer_mu[index](patches)
            layers.append(patches @ projection)
        for hook in model.hooks:
            hook.output = None
        output.append(torch.cat(layers, dim=-1).float().cpu().numpy().astype(np.float16))
    output = np.concatenate(output)
    assert output.shape == (len(paths), 16 * 16, 32)
    np.save(output_path + ".tmp", output)
    os.replace(output_path + ".tmp.npy", output_path)
    print(f"SPIN semantic {output_path}: {output.shape}", flush=True)
    return output
