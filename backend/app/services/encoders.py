import math
from pathlib import Path

import clip
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from clip.model import build_model
from PIL import Image

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


class RemoteCLIPEncoder:
    """Semantic encoder (Text <-> Optical) using RemoteCLIP ViT-B/32 without vanilla CLIP download."""

    def __init__(self, weights_path: Path, device: torch.device):
        self.device = device
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        self.model = build_model(state_dict).to(device).float().eval()

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB")
        img = TF.resize(
            img, 224, interpolation=TF.InterpolationMode.BICUBIC, antialias=True
        )
        img = TF.center_crop(img, [224, 224])
        tensor = TF.normalize(TF.to_tensor(img), CLIP_MEAN, CLIP_STD)
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        tokens = clip.tokenize([text], truncate=True).to(self.device)
        feat = self.model.encode_text(tokens).float()
        return F.normalize(feat, p=2, dim=-1).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> np.ndarray:
        feat = self.model.encode_image(self._preprocess(image)).float()
        return F.normalize(feat, p=2, dim=-1).cpu().numpy().astype(np.float32)


class BranchEncoder(nn.Module):
    def __init__(self, arch: str, embed_dim: int = 512):
        super().__init__()
        self.backbone = timm.create_model(arch, pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features
        self.head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(feat_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), p=2, dim=-1)


class DualCrossModalModel(nn.Module):
    def __init__(self, arch: str, embed_dim: int = 512):
        super().__init__()
        self.sar_encoder = BranchEncoder(arch, embed_dim)
        self.opt_encoder = BranchEncoder(arch, embed_dim)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))


class DualConvNeXtEncoder:
    """Structural cross-modal encoder (SAR <-> Optical) trained in Step 2C."""

    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.device = device
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        self.arch = ckpt["arch"]
        self.img_size = int(ckpt.get("img_size", 256))
        self.embed_dim = int(ckpt.get("embed_dim", 512))
        self.best_metrics = ckpt.get("best_metrics")

        self.model = DualCrossModalModel(self.arch, self.embed_dim)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(device).eval()

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB")
        if img.size != (self.img_size, self.img_size):
            img = TF.resize(img, [self.img_size, self.img_size], antialias=True)
        tensor = TF.normalize(TF.to_tensor(img), IMNET_MEAN, IMNET_STD)
        return tensor.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def _encode(self, branch: nn.Module, image: Image.Image) -> np.ndarray:
        emb = branch(self._preprocess(image)).float()
        return emb.cpu().numpy().astype(np.float32)

    def encode_sar(self, image: Image.Image) -> np.ndarray:
        return self._encode(self.model.sar_encoder, image)

    def encode_opt(self, image: Image.Image) -> np.ndarray:
        return self._encode(self.model.opt_encoder, image)
