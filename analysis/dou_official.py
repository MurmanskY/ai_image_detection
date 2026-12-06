"""官方 DoU 的确定性多层矩缓存与多 seed 评分。"""

import glob
import os
import pickle
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from analysis import cycle_arf_val_univfd as univfd
from baselines.dou import DoU

OUT = os.path.join(os.path.dirname(__file__), "..", "outputs", "dou_official")


def build_model(device):
    method = DoU({"checkpoint": "pretrained/DoU/best.pth", "amp": True})
    transform = method.get_transform(False)
    model = method.build_model().to(device).eval()
    return model, transform


def shard_path(group, dataset, start):
    return os.path.join(OUT, group, f"{dataset}.shard{start:05d}.npz")


def score_path(group, dataset, seed):
    return os.path.join(OUT, group, f"{dataset}.scores_seed{seed}.npy")


def dataset_shards(group, dataset):
    paths = []
    for extension in ("npz", "pt"):
        paths.extend(glob.glob(os.path.join(OUT, group, f"{dataset}.shard*.{extension}")))
    return sorted(paths)


def load_moment_shard(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
        pass
    with np.load(path, allow_pickle=False) as saved:
        return {"mu": torch.from_numpy(saved["mu"]),
                "logvar": torch.from_numpy(saved["logvar"]),
                "paths": saved["paths"], "seconds": float(saved["seconds"])}


@torch.inference_mode()
def extract_moments(model, paths, transform, group, dataset, device, batch_size=32):
    os.makedirs(os.path.join(OUT, group), exist_ok=True)
    timings = []
    for start in range(0, len(paths), 100):
        end = min(start + 100, len(paths))
        path = shard_path(group, dataset, start)
        legacy = os.path.splitext(path)[0] + ".pt"
        if os.path.exists(path):
            continue
        if os.path.exists(legacy):
            try:
                load_moment_shard(legacy)
                continue
            except Exception:
                pass
        loader = DataLoader(univfd.Images(paths[start:end], transform), batch_size=batch_size,
                            num_workers=4, pin_memory=device.type == "cuda")
        mu_rows, logvar_rows = [], []
        start_time = time.perf_counter()
        for images in loader:
            images = images.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _, (mu, logvar), _, _, _ = model.model(images, return_features=True)
            mu_rows.append(mu.float().cpu())
            logvar_rows.append(logvar.float().cpu())
        elapsed = time.perf_counter() - start_time
        output = {"mu": torch.cat(mu_rows), "logvar": torch.cat(logvar_rows),
                  "paths": np.asarray(paths[start:end]), "seconds": elapsed}
        assert len(output["mu"]) == end - start
        assert torch.isfinite(output["mu"]).all() and torch.isfinite(output["logvar"]).all()
        with open(path + ".tmp", "wb") as f:
            np.savez(f, mu=output["mu"].numpy(), logvar=output["logvar"].numpy(),
                     paths=output["paths"], seconds=output["seconds"])
        verified = load_moment_shard(path + ".tmp")
        assert torch.equal(verified["mu"], output["mu"])
        assert torch.equal(verified["logvar"], output["logvar"])
        os.replace(path + ".tmp", path)
        if os.path.exists(legacy):
            os.remove(legacy)
        timings.append(elapsed)
        print(f"DoU moments {group}/{dataset} [{start}:{end}] {elapsed:.2f}s", flush=True)
    return timings


@torch.inference_mode()
def score_moments(model, group, dataset, seed, device):
    output_path = score_path(group, dataset, seed)
    if os.path.exists(output_path):
        return np.load(output_path)
    core = model.model
    scores = []
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        prompts = core.prompt_learner()
        text_features = core.text_encoder(prompts, core.tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        weights = torch.softmax(core.alpha, dim=1)
        logit_scale = core.logit_scale.exp()
        for shard in dataset_shards(group, dataset):
            features = load_moment_shard(shard)
            mu = features["mu"].to(device)
            logvar = features["logvar"].to(device)
            std = torch.exp(0.5 * logvar)
            z_stack = torch.stack([
                mu[:, index] + std[:, index] * torch.randn_like(std[:, index])
                for index in range(mu.shape[1])
            ], dim=1)
            weight = weights.to(z_stack.dtype)
            if weight.size(0) != z_stack.size(0):
                weight = weight.expand(z_stack.size(0), -1, -1)
            z = (weight * z_stack).sum(dim=1).to(core.dtype)
            image_features = z @ core.clip.visual.proj
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = logit_scale * image_features @ text_features.t()
            scores.append(logits.softmax(dim=-1)[:, 1].float().cpu().numpy())
    output = np.concatenate(scores)
    np.save(output_path + ".tmp", output)
    os.replace(output_path + ".tmp.npy", output_path)
    return output


def scores_or_extract(model, paths, transform, group, dataset, seeds, device, batch_size=32):
    extract_moments(model, paths, transform, group, dataset, device, batch_size)
    return {seed: score_moments(model, group, dataset, seed, device) for seed in seeds}


@torch.inference_mode()
def verify_direct_equivalence(model, paths, transform, device, seed=123):
    images = torch.stack([transform(Image.open(path).convert("RGB")) for path in paths])
    images = images.to(device)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
        direct = model.model(images).softmax(dim=-1)[:, 1].float().cpu().numpy()
    extract_moments(model, paths, transform, "verification", "pair", device, batch_size=len(paths))
    cached = score_moments(model, "verification", "pair", seed, device)
    error = float(np.max(np.abs(direct - cached)))
    report = {"seed": seed, "direct": direct.tolist(), "cached": cached.tolist(),
              "max_error": error, "passed": bool(error <= 1e-5)}
    with open(os.path.join(OUT, "direct_cache_equivalence.json"), "w") as f:
        import json
        json.dump(report, f, indent=2)
    assert report["passed"], report
    return report
