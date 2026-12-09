"""Step 2C: Symmetric Dual ConvNeXt-Tiny training for SAR <-> Optical retrieval.

Trains two independent ConvNeXt-Tiny encoders (SAR and Optical) with symmetric
InfoNCE loss on scene-disjoint SEN12MS pairs and evaluates exact FAISS cosine
retrieval on 4 held-out validation scenes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import faiss
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ARCH = "convnext_tiny.fb_in22k_ft_in1k"
IMG_SIZE = 256
EMBED_DIM = 512

# Exact 4 unseen validation scenes locked across Step 2A, 2B, and 2C
VAL_SCENES = {
    "ROIs1970_fall_s145",
    "ROIs1970_fall_s67",
    "ROIs1970_fall_s71",
    "ROIs1970_fall_s72",
}

IMNET_MEAN = [0.485, 0.456, 0.406]
IMNET_STD = [0.229, 0.224, 0.225]

SPLIT_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)_(SAR|OPT)\.(png|jpg|jpeg)$",
    re.IGNORECASE,
)
STITCHED_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)\.(png|jpg|jpeg)$",
    re.IGNORECASE,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def discover_pairs(root_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """Auto-discover either pre-split SAR/OPT PNGs or 2:1 stitched patches."""
    sar_files: dict[str, tuple[str, str]] = {}
    opt_files: dict[str, tuple[str, str]] = {}
    stitched_files: dict[str, tuple[str, str]] = {}

    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            m_split = SPLIT_RE.match(fname)
            if m_split:
                roi, season, sgrp, scene, patch, mod, _ = m_split.groups()
                key = f"{roi}_{season}_{sgrp}_{scene}_{patch}"
                scene_id = f"{roi}_{season.lower()}_s{scene}"
                full = os.path.join(dirpath, fname)
                if mod.upper() == "SAR":
                    sar_files[key] = (full, scene_id)
                else:
                    opt_files[key] = (full, scene_id)
                continue

            m_stitch = STITCHED_RE.match(fname)
            if m_stitch:
                roi, season, sgrp, scene, patch, _ = m_stitch.groups()
                key = f"{roi}_{season}_{sgrp}_{scene}_{patch}"
                scene_id = f"{roi}_{season.lower()}_s{scene}"
                stitched_files[key] = (os.path.join(dirpath, fname), scene_id)

    matched_split = sorted(set(sar_files.keys()) & set(opt_files.keys()))
    if matched_split:
        print(f"Found {len(matched_split)} PRE-SPLIT SAR/OPT pairs.")
        records = [
            {
                "key": k,
                "mode": "split",
                "sar": sar_files[k][0],
                "opt": opt_files[k][0],
                "scene": sar_files[k][1],
            }
            for k in matched_split
        ]
    elif stitched_files:
        print(f"Found {len(stitched_files)} STITCHED SAR|OPT paired images.")
        records = [
            {
                "key": k,
                "mode": "stitched",
                "path": stitched_files[k][0],
                "scene": stitched_files[k][1],
            }
            for k in sorted(stitched_files.keys())
        ]
    else:
        raise RuntimeError(f"No SEN12MS images found under {root_dir}. Check --data-dir.")

    train_recs = [r for r in records if r["scene"] not in VAL_SCENES]
    val_recs = [r for r in records if r["scene"] in VAL_SCENES]
    print(f"Split -> TRAIN: {len(train_recs)} pairs | VAL: {len(val_recs)} pairs")
    return train_recs, val_recs


class DualSAROpticalDataset(Dataset):
    """Synchronized D4 geometric transforms + sensor-specific photometric jitter."""

    def __init__(self, records: list[dict], is_train: bool = True, img_size: int = IMG_SIZE):
        self.records = records
        self.is_train = is_train
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.records)

    def _load_pair(self, rec: dict) -> tuple[Image.Image, Image.Image]:
        if rec["mode"] == "split":
            with Image.open(rec["sar"]) as s_img, Image.open(rec["opt"]) as o_img:
                return s_img.convert("RGB"), o_img.convert("RGB")
        with Image.open(rec["path"]) as raw:
            img = raw.convert("RGB")
            w, h = img.size
            if w != 2 * h:
                raise ValueError(f"Expected 2:1 stitched image, got {w}x{h} for {rec['path']}")
            return img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sar, opt = self._load_pair(self.records[idx])

        if self.is_train:
            if random.random() < 0.5:
                sar, opt = TF.hflip(sar), TF.hflip(opt)
            if random.random() < 0.5:
                sar, opt = TF.vflip(sar), TF.vflip(opt)
            k = random.randint(0, 3)
            if k > 0:
                angle = 90 * k
                sar, opt = TF.rotate(sar, angle), TF.rotate(opt, angle)

            w, h = sar.size
            scale = random.uniform(0.75, 1.0)
            crop_h, crop_w = int(round(h * scale)), int(round(w * scale))
            top = random.randint(0, h - crop_h)
            left = random.randint(0, w - crop_w)
            sar = TF.resized_crop(
                sar, top, left, crop_h, crop_w, [self.img_size, self.img_size], antialias=True
            )
            opt = TF.resized_crop(
                opt, top, left, crop_h, crop_w, [self.img_size, self.img_size], antialias=True
            )

            # Sensor-specific radiometric jitter
            if random.random() < 0.5:
                sar = TF.adjust_brightness(sar, random.uniform(0.85, 1.15))
                sar = TF.adjust_contrast(sar, random.uniform(0.85, 1.15))
            if random.random() < 0.5:
                opt = TF.adjust_brightness(opt, random.uniform(0.85, 1.15))
                opt = TF.adjust_contrast(opt, random.uniform(0.85, 1.15))
                opt = TF.adjust_saturation(opt, random.uniform(0.85, 1.15))
        else:
            if sar.size != (self.img_size, self.img_size):
                sar = TF.resize(sar, [self.img_size, self.img_size], antialias=True)
            if opt.size != (self.img_size, self.img_size):
                opt = TF.resize(opt, [self.img_size, self.img_size], antialias=True)

        sar_t = TF.to_tensor(sar)
        if self.is_train and random.random() < 0.3:
            noise = 1.0 + torch.randn_like(sar_t) * 0.05
            sar_t = (sar_t * noise).clamp(0.0, 1.0)

        sar_t = TF.normalize(sar_t, IMNET_MEAN, IMNET_STD)
        opt_t = TF.normalize(TF.to_tensor(opt), IMNET_MEAN, IMNET_STD)
        return sar_t, opt_t


class BranchEncoder(nn.Module):
    def __init__(
        self,
        arch: str = ARCH,
        embed_dim: int = EMBED_DIM,
        drop_path: float = 0.2,
        pretrained: bool = True,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            arch, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path
        )
        if grad_checkpointing:
            self.backbone.set_grad_checkpointing(True)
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
    def __init__(
        self,
        arch: str = ARCH,
        embed_dim: int = EMBED_DIM,
        drop_path: float = 0.2,
        pretrained: bool = True,
        grad_checkpointing: bool = True,
    ):
        super().__init__()
        self.sar_encoder = BranchEncoder(
            arch, embed_dim, drop_path, pretrained=pretrained, grad_checkpointing=grad_checkpointing
        )
        self.opt_encoder = BranchEncoder(
            arch, embed_dim, drop_path, pretrained=pretrained, grad_checkpointing=grad_checkpointing
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, sar_t: torch.Tensor, opt_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sar_encoder(sar_t), self.opt_encoder(opt_t)


def symmetric_infonce_loss(
    sar_emb: torch.Tensor, opt_emb: torch.Tensor, logit_scale: torch.Tensor
) -> torch.Tensor:
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * (sar_emb @ opt_emb.T)
    labels = torch.arange(len(sar_emb), device=sar_emb.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def compute_retrieval_metrics(queries: np.ndarray, gallery: np.ndarray) -> dict[str, float]:
    q = np.ascontiguousarray(queries, dtype=np.float32)
    g = np.ascontiguousarray(gallery, dtype=np.float32)
    faiss.normalize_L2(q)
    faiss.normalize_L2(g)

    index = faiss.IndexFlatIP(g.shape[1])
    index.add(g)
    distances, indices = index.search(q, 50)

    n = len(q)
    gt = np.arange(n)[:, None]
    hits = indices == gt
    _, hit_cols = np.where(hits)

    return {
        "R@1": float(hits[:, :1].any(axis=1).mean() * 100),
        "R@5": float(hits[:, :5].any(axis=1).mean() * 100),
        "R@10": float(hits[:, :10].any(axis=1).mean() * 100),
        "R@50": float(hits[:, :50].any(axis=1).mean() * 100),
        "MRR@50": float(np.sum(1.0 / (hit_cols + 1)) / n),
        "true_sim": float(np.sum(q * g, axis=1).mean()),
        "top1_sim": float(distances[:, 0].mean()),
    }


@torch.no_grad()
def encode_val_both(
    model: DualCrossModalModel, val_loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    sar_list, opt_list = [], []
    use_amp = device.type == "cuda"
    for sar_t, opt_t in val_loader:
        sar_t = sar_t.to(device, non_blocking=True)
        opt_t = opt_t.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, enabled=use_amp):
            s_emb, o_emb = model(sar_t, opt_t)
        sar_list.append(s_emb.float().cpu().numpy())
        opt_list.append(o_emb.float().cpu().numpy())
    return np.concatenate(sar_list, axis=0), np.concatenate(opt_list, axis=0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Step 2C Dual ConvNeXt-Tiny retrieval model.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/gallery"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ase_v2_dual"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--backbone-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--drop-path", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 2))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Step 2C training (verified on Tesla T4 15 GB).")
    device = torch.device("cuda")
    print(f"Device: {torch.cuda.get_device_name(0)} | Workers: {args.num_workers}")

    train_recs, val_recs = discover_pairs(args.data_dir)
    train_loader = DataLoader(
        DualSAROpticalDataset(train_recs, is_train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        DualSAROpticalDataset(val_recs, is_train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    model = DualCrossModalModel(arch=ARCH, embed_dim=EMBED_DIM, drop_path=args.drop_path).to(device)
    backbone_params = list(model.sar_encoder.backbone.parameters()) + list(
        model.opt_encoder.backbone.parameters()
    )
    head_params = (
        list(model.sar_encoder.head.parameters())
        + list(model.opt_encoder.head.parameters())
        + [model.logit_scale]
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.backbone_lr},
            {"params": head_params, "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )

    def lr_lambda(ep: int) -> float:
        if ep < args.warmup_epochs:
            return float(ep + 1) / float(args.warmup_epochs)
        progress = (ep - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_score = -1.0
    best_metrics = None
    history = []

    print("=" * 114)
    print(
        f"STEP 2C: SYMMETRIC DUAL CONVNEXT-TINY ({args.epochs} epochs, "
        f"batch={args.batch_size}, img={IMG_SIZE})"
    )
    print("=" * 114)

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0

        for sar_t, opt_t in train_loader:
            sar_t = sar_t.to(device, non_blocking=True)
            opt_t = opt_t.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                sar_emb, opt_emb = model(sar_t, opt_t)
                loss = symmetric_infonce_loss(sar_emb, opt_emb, model.logit_scale)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        val_sar, val_opt = encode_val_both(model, val_loader, device)
        m_s2o = compute_retrieval_metrics(val_sar, val_opt)
        m_o2s = compute_retrieval_metrics(val_opt, val_sar)
        score = 0.5 * (m_s2o["R@10"] + m_o2s["R@10"])
        dt = time.perf_counter() - t0

        marker = ""
        if score > best_score:
            best_score = score
            best_metrics = {"epoch": epoch, "SAR_to_OPT": m_s2o, "OPT_to_SAR": m_o2s}
            ckpt_path = args.output_dir / "dual_convnext_best.pt"
            torch.save(
                {
                    "arch": ARCH,
                    "img_size": IMG_SIZE,
                    "embed_dim": EMBED_DIM,
                    "val_scenes": sorted(VAL_SCENES),
                    "best_metrics": best_metrics,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = " *"

        history.append({"epoch": epoch, "loss": avg_loss, "s2o": m_s2o, "o2s": m_o2s})
        print(
            f"Ep {epoch:>2}/{args.epochs} ({dt:4.1f}s) | Loss: {avg_loss:.4f} | "
            f"S->O R@1/5/10/50: {m_s2o['R@1']:5.2f}/{m_s2o['R@5']:5.2f}/"
            f"{m_s2o['R@10']:5.2f}/{m_s2o['R@50']:5.2f}% | "
            f"O->S R@1/5/10/50: {m_o2s['R@1']:5.2f}/{m_o2s['R@5']:5.2f}/"
            f"{m_o2s['R@10']:5.2f}/{m_o2s['R@50']:5.2f}% | "
            f"Sim: {m_s2o['true_sim']:.3f}/{m_s2o['top1_sim']:.3f}{marker}"
        )

    bench_path = args.output_dir / "benchmark_step2c.json"
    bench_path.write_text(json.dumps({"best": best_metrics, "history": history}, indent=2))

    print("=" * 114)
    print(f"DONE! Best Epoch: {best_metrics['epoch']}")
    print("Best SAR -> OPT:", best_metrics["SAR_to_OPT"])
    print("Best OPT -> SAR:", best_metrics["OPT_to_SAR"])
    print(f"Checkpoint saved: {args.output_dir / 'dual_convnext_best.pt'}")
    print("=" * 114)


if __name__ == "__main__":
    main()
