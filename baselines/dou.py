import importlib.util
import os

import torch
import torch.nn as nn
from torchvision import transforms as T

from .base import BaseMethod, METHODS


def load_official_module(relative_path):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "DoU"))
    path = os.path.join(root, relative_path)
    name = "dou_official_" + relative_path.replace("/", "_").replace(".py", "")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DoUScoreModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model(images).softmax(dim=-1)[:, 1]


@METHODS.register("dou")
class DoU(BaseMethod):
    """DoU (CVPR 2026) 官方多层 CLIP/CIB/AFCL 检测器，使用发布权重迁移评估。"""

    requires_training = False
    score_type = "probability"

    def get_transform(self, train):
        if train:
            raise ValueError("当前官方 DoU 发布仅支持评估，未提供训练脚本")
        dataset = load_official_module("dataset/dataset.py")
        return T.Compose([
            T.Lambda(lambda image: dataset.translate_duplicate(image, 224)),
            T.CenterCrop(224), T.ToTensor(),
            T.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                        std=[0.26862954, 0.26130258, 0.27577711]),
        ])

    def build_model(self):
        dou = load_official_module("models/dou.py")
        options = load_official_module("utils/options.py")
        cfg = options.TrainCfg(method="DoUNet", model_name="ViT-L/14",
                               classnames=("real", "generated"), learn_logit_scale=False,
                               amp=self.cfg.get("amp", True))
        backbone = dou.load_clip_to_cpu(cfg).eval()
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)
        model = dou.DoUNet(cfg, backbone)
        checkpoint_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..",
            self.cfg.get("checkpoint", "pretrained/DoU/best.pth")))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        report = model.load_state_dict(checkpoint["model"], strict=False)
        if report.missing_keys or report.unexpected_keys:
            raise RuntimeError(f"DoU checkpoint mismatch: {report}")
        return DoUScoreModel(model.eval())
