"""Export L2-normalized structural vectors for all 15,999 SAR/OPT pairs.

Reads a trained Step 2C checkpoint (`dual_convnext_best.pt`) and generates:
- struct_sar_vectors.npy
- struct_opt_vectors.npy
- struct_keys.npy
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from train_dual_convnext import (
    DualCrossModalModel,
    DualSAROpticalDataset,
    discover_pairs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export structural embeddings from trained checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=Path("dataset/gallery"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/dual_convnext_best.pt"))
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 2))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    eval_model = DualCrossModalModel(
        arch=ckpt["arch"],
        embed_dim=ckpt["embed_dim"],
        drop_path=0.0,
        pretrained=False,
        grad_checkpointing=False,
    ).to(device)
    eval_model.load_state_dict(ckpt["state_dict"])
    eval_model.eval()

    tr_recs, va_recs = discover_pairs(args.data_dir)
    all_recs = sorted(tr_recs + va_recs, key=lambda r: r["key"])
    all_keys = np.array([r["key"] for r in all_recs])

    full_loader = DataLoader(
        DualSAROpticalDataset(all_recs, is_train=False, img_size=ckpt.get("img_size", 256)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    sar_embs, opt_embs = [], []
    use_amp = device.type == "cuda"
    with torch.no_grad():
        for sar_t, opt_t in full_loader:
            sar_t = sar_t.to(device, non_blocking=True)
            opt_t = opt_t.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, enabled=use_amp):
                s_e, o_e = eval_model(sar_t, opt_t)
            sar_embs.append(s_e.float().cpu().numpy())
            opt_embs.append(o_e.float().cpu().numpy())

    sar_np = np.concatenate(sar_embs, axis=0).astype(np.float32)
    opt_np = np.concatenate(opt_embs, axis=0).astype(np.float32)

    np.save(args.output_dir / "struct_sar_vectors.npy", sar_np)
    np.save(args.output_dir / "struct_opt_vectors.npy", opt_np)
    np.save(args.output_dir / "struct_keys.npy", all_keys)

    print(f"Exported {len(all_keys)} pairs on {device.type} in {time.perf_counter() - t0:.1f}s")
    print(f"SAR shape: {sar_np.shape} | norm: {np.linalg.norm(sar_np, axis=1).mean():.4f}")
    print(f"OPT shape: {opt_np.shape} | norm: {np.linalg.norm(opt_np, axis=1).mean():.4f}")


if __name__ == "__main__":
    main()
