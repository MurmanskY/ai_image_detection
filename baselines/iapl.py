import importlib
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T

from .base import BaseMethod, METHODS


def load_iapl_model_class():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "IAPL"))
    sys.path.insert(0, root)
    if "iapl_official" not in sys.modules:
        package = type(sys)("iapl_official")
        package.__path__ = [root]
        package.__package__ = "iapl_official"
        sys.modules["iapl_official"] = package
    return importlib.import_module("iapl_official.models").CLIPModel


def binary_entropy(logits, selection_p=0.2):
    select_num = int(len(logits) * selection_p)
    with torch.no_grad():
        confidence = F.softmax(torch.abs(torch.sigmoid(logits) - 0.5) * 2, dim=0)
        _, index = torch.topk(confidence, select_num, dim=0)
    probs = torch.sigmoid(logits)
    avg_probs = probs[index].mean()
    loss = -(avg_probs * torch.log(avg_probs + 1e-8)
             + (1 - avg_probs) * torch.log(1 - avg_probs + 1e-8))
    return loss, index


class IAPLScoreModel(nn.Module):
    def __init__(self, core, tta_steps=2, lr=0.005, selection_p=0.2):
        super().__init__()
        self.core = core
        self.tta_steps = tta_steps
        self.lr = lr
        self.selection_p = selection_p
        self.core.freeze_tta()
        self.register_buffer("pretrained_ctx", self.core.prompt_learner.ctx.detach().clone(),
                             persistent=False)

    def forward(self, images):
        if images.dim() != 5:
            raise ValueError("IAPL expects [batch, views, channels, height, width]")
        device = images.device
        outputs = []
        for views in images:
            with torch.no_grad():
                self.core.prompt_learner.ctx.copy_(self.pretrained_ctx)
            optimizer = torch.optim.AdamW([self.core.prompt_learner.ctx], lr=self.lr)
            with torch.enable_grad():
                for _ in range(self.tta_steps):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                            enabled=device.type == "cuda"):
                        self.core.train()
                        logits, _, _ = self.core(views)
                        loss, index = binary_entropy(logits.squeeze(), self.selection_p)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16,
                                                     enabled=device.type == "cuda"):
                self.core.eval()
                logits = self.core(views[index])
                probabilities = logits.sigmoid()
                confidence_index = torch.max(torch.abs(probabilities - 0.5), dim=0)[1]
                outputs.append(probabilities[confidence_index].reshape(-1)[0])
        return torch.stack(outputs)


@METHODS.register("iapl")
class IAPL(BaseMethod):
    """IAPL (CVPR 2026) 官方 SD1.4 权重 + 单图多视图 TTA 与最优输入选择。"""

    requires_training = False
    score_type = "probability"

    def get_transform(self, train):
        if train:
            raise ValueError("统一 baseline 使用官方 IAPL 权重；训练请使用官方 run_genimage.sh")
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "third_party", "IAPL"))
        sys.path.insert(0, root)
        from augmix import AugMixAugmenter
        base = T.Compose([T.Resize((256, 256)), T.CenterCrop(224)])
        preprocess = T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.481, 0.458, 0.408], std=[0.269, 0.261, 0.276]),
        ])
        augmenter = AugMixAugmenter(base, 256, 224, preprocess, n_views=31,
                                    augmix=False, dataset="GenImage")
        return lambda image: torch.stack(augmenter(image))

    def build_model(self):
        clip_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", self.cfg.get("clip_path", "pretrained/clip/ViT-L-14.pt")))
        args = SimpleNamespace(
            n_ctx=2, prompt_depth=9, image_size=224, vision_width=1024,
            vit_adapter_list=[3, 7, 11, 15, 19, 23], text_adapter_list=[],
            gate=True, condition=True, tta=True, clip_path=clip_path,
            loss_adapter=1.0, use_contrast=False, loss_contrast=1.0,
            loss_condition=1.0, smooth=True,
        )
        core = load_iapl_model_class()(args)
        checkpoint_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", self.cfg.get(
                "checkpoint", "pretrained/IAPL/checkpoint_best_acc_sd14.pth")))
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        core.load_state_dict(checkpoint["model"], strict=True)
        return IAPLScoreModel(core, tta_steps=self.cfg.get("tta_steps", 2),
                              lr=self.cfg.get("tta_lr", 0.005),
                              selection_p=self.cfg.get("selection_p", 0.2))
