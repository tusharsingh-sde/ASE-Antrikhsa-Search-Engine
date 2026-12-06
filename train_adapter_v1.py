import json
import math
import os
import re
import time
from collections import defaultdict

import faiss
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

VEC_PATH = "database_vectors.npy"
NAME_PATH = "database_names.npy"
SPLIT_PATH = "splits.json"
ADAPTER_SAVE_PATH = "models/sar_adapter_v1.pt"

SEED = 42
VAL_RATIO = 0.20
EPOCHS = 50
BATCH_SIZE = 512
LR = 1e-3
WEIGHT_DECAY = 1e-2

FILENAME_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)_(SAR|OPT)\.\w+$",
    re.IGNORECASE,
)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SARToOptAdapter(nn.Module):
    """Maps L2-normalized RemoteCLIP SAR vectors into the frozen Optical/Text space."""

    def __init__(self, dim: int = 512, hidden_dim: int = 1024, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
        )
        # Learnable temperature (same parameterization as CLIP)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.net(x)
        return F.normalize(out, p=2, dim=-1)


def symmetric_infonce_loss(sar_emb: torch.Tensor, opt_emb: torch.Tensor, logit_scale: torch.Tensor):
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * (sar_emb @ opt_emb.T)
    labels = torch.arange(len(sar_emb), device=sar_emb.device)
    loss_s2o = F.cross_entropy(logits, labels)
    loss_o2s = F.cross_entropy(logits.T, labels)
    return 0.5 * (loss_s2o + loss_o2s)


def build_scene_split(names: np.ndarray, val_ratio: float = 0.20):
    sar_map, opt_map = {}, {}
    scene_to_keys = defaultdict(list)
    season_to_scenes = defaultdict(set)

    for idx, raw_name in enumerate(names):
        name = str(raw_name).strip()
        m = FILENAME_RE.match(name)
        if not m:
            continue
        roi, season, sensor_grp, scene, patch, modality = m.groups()
        pair_key = f"{roi}_{season}_{sensor_grp}_{scene}_{patch}"
        scene_id = f"{roi}_{season.lower()}_s{scene}"
        if modality.upper() == "SAR":
            sar_map[pair_key] = idx
        else:
            opt_map[pair_key] = idx
            scene_to_keys[scene_id].append(pair_key)
            season_to_scenes[season.lower()].add(scene_id)

    # Filter to exact matched pairs
    for scene_id in list(scene_to_keys.keys()):
        scene_to_keys[scene_id] = sorted(
            k for k in scene_to_keys[scene_id] if k in sar_map and k in opt_map
        )

    all_scenes = sorted(scene_to_keys.keys(), key=lambda s: len(scene_to_keys[s]), reverse=True)
    total_pairs = sum(len(v) for v in scene_to_keys.values())
    target_val = int(total_pairs * val_ratio)

    print(f"\n[1] SCENE BREAKDOWN ({len(all_scenes)} scenes, {total_pairs} total pairs)")
    print("-" * 75)
    for s in all_scenes:
        print(f"  {s:<32} : {len(scene_to_keys[s]):>5} pairs")

    # Season-aware greedy split: keep at least 1 scene per season in train
    val_scenes, train_scenes = [], []
    val_count = 0

    for season, s_set in sorted(season_to_scenes.items()):
        ordered = sorted(s_set, key=lambda s: len(scene_to_keys[s]), reverse=True)
        if len(ordered) == 1:
            # Only 1 scene in this season -> keep in train so model sees it
            train_scenes.append(ordered[0])
            continue
        # Reserve largest scene of season for train, greedily fill val from remaining
        train_scenes.append(ordered[0])
        season_target = int(sum(len(scene_to_keys[s]) for s in ordered) * val_ratio)
        season_val = 0
        for s in ordered[1:]:
            c = len(scene_to_keys[s])
            if season_val + c <= season_target * 1.15 and val_count + c <= target_val * 1.15:
                val_scenes.append(s)
                season_val += c
                val_count += c
            else:
                train_scenes.append(s)

    train_keys = [k for s in sorted(train_scenes) for k in scene_to_keys[s]]
    val_keys = [k for s in sorted(val_scenes) for k in scene_to_keys[s]]

    print("-" * 75)
    print(f"  TRAIN : {len(train_scenes):>2} scenes | {len(train_keys):>5} pairs ({len(train_keys)/total_pairs*100:.1f}%)")
    print(f"  VAL   : {len(val_scenes):>2} scenes | {len(val_keys):>5} pairs ({len(val_keys)/total_pairs*100:.1f}%)")
    print(f"  Val scenes: {sorted(val_scenes)}")

    split_data = {
        "seed": SEED,
        "train_scenes": sorted(train_scenes),
        "val_scenes": sorted(val_scenes),
        "train_count": len(train_keys),
        "val_count": len(val_keys),
    }
    with open(SPLIT_PATH, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    train_sar = [sar_map[k] for k in train_keys]
    train_opt = [opt_map[k] for k in train_keys]
    val_sar = [sar_map[k] for k in val_keys]
    val_opt = [opt_map[k] for k in val_keys]
    return train_sar, train_opt, val_sar, val_opt


def evaluate(queries: np.ndarray, gallery: np.ndarray):
    q = np.ascontiguousarray(queries.copy(), dtype=np.float32)
    g = np.ascontiguousarray(gallery.copy(), dtype=np.float32)
    faiss.normalize_L2(q)
    faiss.normalize_L2(g)

    index = faiss.IndexFlatIP(g.shape[1])
    index.add(g)
    distances, indices = index.search(q, 50)

    n = len(q)
    gt = np.arange(n)[:, None]
    hits = indices == gt

    r1 = hits[:, :1].any(axis=1).mean() * 100
    r5 = hits[:, :5].any(axis=1).mean() * 100
    r10 = hits[:, :10].any(axis=1).mean() * 100
    r50 = hits[:, :50].any(axis=1).mean() * 100
    _, hit_cols = np.where(hits)
    mrr50 = float(np.sum(1.0 / (hit_cols + 1)) / n)
    true_sim = float(np.sum(q * g, axis=1).mean())
    top1_sim = float(distances[:, 0].mean())

    return {
        "R@1": r1, "R@5": r5, "R@10": r10, "R@50": r50,
        "MRR@50": mrr50, "true_sim": true_sim, "top1_sim": top1_sim,
    }


def print_metrics(label: str, m: dict):
    print(
        f"  {label:<30} | "
        f"R@1: {m['R@1']:5.2f}% | R@5: {m['R@5']:5.2f}% | R@10: {m['R@10']:5.2f}% | "
        f"R@50: {m['R@50']:5.2f}% | MRR: {m['MRR@50']:.4f} | "
        f"Sim(true/top1): {m['true_sim']:.3f}/{m['top1_sim']:.3f}"
    )


def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 108)
    print(f"ASE V2 — STEP 2A: SCENE SPLIT & FROZEN-SPACE SAR->OPT ADAPTER DIAGNOSTIC (device: {device})")
    print("=" * 108)

    vectors = np.load(VEC_PATH).astype(np.float32)
    names = np.load(NAME_PATH)

    tr_sar_idx, tr_opt_idx, va_sar_idx, va_opt_idx = build_scene_split(names, VAL_RATIO)

    # Pre-normalize inputs and frozen optical targets
    X_train = F.normalize(torch.tensor(vectors[tr_sar_idx]), p=2, dim=-1)
    Y_train = F.normalize(torch.tensor(vectors[tr_opt_idx]), p=2, dim=-1)
    X_val = F.normalize(torch.tensor(vectors[va_sar_idx]), p=2, dim=-1)
    Y_val = F.normalize(torch.tensor(vectors[va_opt_idx]), p=2, dim=-1)

    print(f"\n[2] ZERO-SHOT BASELINE ON EXACT VAL SPLIT ({len(X_val)} pairs)")
    print("-" * 108)
    zs_s2o = evaluate(X_val.numpy(), Y_val.numpy())
    zs_o2s = evaluate(Y_val.numpy(), X_val.numpy())
    print_metrics("Zero-Shot VAL  SAR -> OPT", zs_s2o)
    print_metrics("Zero-Shot VAL  OPT -> SAR", zs_o2s)

    # Training setup
    loader = DataLoader(
        TensorDataset(X_train, Y_train),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
    )

    model = SARToOptAdapter(dim=512, hidden_dim=1024, dropout=0.2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_score = -1.0
    best_state = None
    t_start = time.perf_counter()

    print(f"\n[3] TRAINING SAR->OPT ADAPTER ({EPOCHS} epochs, batch={BATCH_SIZE})")
    print("-" * 108)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            pred_sar = model(bx)
            loss = symmetric_infonce_loss(pred_sar, by, model.logit_scale)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        avg_loss = total_loss / len(loader)

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val.to(device)).cpu().numpy()
            m_s2o = evaluate(val_pred, Y_val.numpy())
            m_o2s = evaluate(Y_val.numpy(), val_pred)
            score = 0.5 * (m_s2o["R@10"] + m_o2s["R@10"])
            marker = ""
            if score > best_score:
                best_score = score
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                marker = " ★"
            print(
                f"  Epoch {epoch:>2}/{EPOCHS} | Loss: {avg_loss:.4f} | "
                f"Val S->O R@1/5/10: {m_s2o['R@1']:5.2f}/{m_s2o['R@5']:5.2f}/{m_s2o['R@10']:5.2f}% | "
                f"Val O->S R@1/5/10: {m_o2s['R@1']:5.2f}/{m_o2s['R@5']:5.2f}/{m_o2s['R@10']:5.2f}%{marker}"
            )

    elapsed = time.perf_counter() - t_start
    os.makedirs(os.path.dirname(ADAPTER_SAVE_PATH), exist_ok=True)
    torch.save(best_state, ADAPTER_SAVE_PATH)

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_pred = model(X_val.to(device)).cpu().numpy()
        tr_pred = model(X_train[: len(X_val)].to(device)).cpu().numpy()

    print(f"\n[4] FINAL DIAGNOSTIC SUMMARY (Trained in {elapsed:.1f}s | Saved: {ADAPTER_SAVE_PATH})")
    print("-" * 108)
    print_metrics("Zero-Shot VAL  SAR -> OPT", zs_s2o)
    print_metrics("Adapter   VAL  SAR -> OPT", evaluate(val_pred, Y_val.numpy()))
    print_metrics("Adapter   TRN* SAR -> OPT", evaluate(tr_pred, Y_train[: len(X_val)].numpy()))
    print("-" * 108)
    print_metrics("Zero-Shot VAL  OPT -> SAR", zs_o2s)
    print_metrics("Adapter   VAL  OPT -> SAR", evaluate(Y_val.numpy(), val_pred))
    print_metrics("Adapter   TRN* OPT -> SAR", evaluate(Y_train[: len(X_val)].numpy(), tr_pred))
    print("=" * 108)
    print("(*TRN evaluated on same-sized subset as VAL for apples-to-apples overfitting check)")


if __name__ == "__main__":
    main()
