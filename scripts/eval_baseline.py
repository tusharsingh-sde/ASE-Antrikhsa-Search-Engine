import re
import time
from collections import Counter
import numpy as np
import faiss

VEC_PATH = "database_vectors.npy"
NAME_PATH = "database_names.npy"

# Matches SEN12MS pattern like: ROIs1868_summer_s1_59_p1000_OPT.png
FILENAME_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)_(SAR|OPT)\.\w+$",
    re.IGNORECASE,
)


def evaluate_retrieval(queries: np.ndarray, gallery: np.ndarray, use_cosine: bool, label: str):
    q = np.ascontiguousarray(queries.copy(), dtype=np.float32)
    g = np.ascontiguousarray(gallery.copy(), dtype=np.float32)
    dim = g.shape[1]

    if use_cosine:
        faiss.normalize_L2(q)
        faiss.normalize_L2(g)
        index = faiss.IndexFlatIP(dim)
    else:
        index = faiss.IndexFlatL2(dim)

    t0 = time.perf_counter()
    index.add(g)
    distances, indices = index.search(q, 50)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    n = len(q)
    gt = np.arange(n)[:, None]
    hits = indices == gt

    r1 = hits[:, :1].any(axis=1).mean() * 100
    r5 = hits[:, :5].any(axis=1).mean() * 100
    r10 = hits[:, :10].any(axis=1).mean() * 100
    r50 = hits[:, :50].any(axis=1).mean() * 100

    _, hit_cols = np.where(hits)
    mrr50 = float(np.sum(1.0 / (hit_cols + 1)) / n)

    print(
        f"  {label:<28} | "
        f"R@1: {r1:5.2f}% | R@5: {r5:5.2f}% | R@10: {r10:5.2f}% | "
        f"R@50: {r50:5.2f}% | MRR@50: {mrr50:.4f} | ({elapsed_ms:.0f}ms)"
    )

    if use_cosine:
        true_pair_sim = float(np.sum(q * g, axis=1).mean())
        top1_sim = float(distances[:, 0].mean())
        print(
            f"    ↳ Cosine Stats -> True-Pair Mean: {true_pair_sim:.4f} | "
            f"Retrieved Top-1 Mean: {top1_sim:.4f}"
        )


def main():
    print("=" * 95)
    print("ASE V2 — STEP 1: DATASET AUDIT & ZERO-SHOT BASELINE")
    print("=" * 95)

    vectors = np.load(VEC_PATH).astype(np.float32)
    names = np.load(NAME_PATH)

    # 1. Vector Sanity Check
    norms = np.linalg.norm(vectors, axis=1)
    print(f"\n[1] VECTOR STATS")
    print(f"  Shape        : {vectors.shape} (dtype: {vectors.dtype})")
    print(f"  NaN / Inf    : {np.isnan(vectors).sum()} / {np.isinf(vectors).sum()}")
    print(f"  L2 Norm      : min={norms.min():.4f}, mean={norms.mean():.4f}, max={norms.max():.4f}")

    # 2. Metadata Parsing & Pair Matching
    sar_map = {}
    opt_map = {}
    unmatched = []
    seasons = Counter()
    rois = Counter()
    scenes = Counter()

    for idx, raw_name in enumerate(names):
        name = str(raw_name).strip()
        m = FILENAME_RE.match(name)
        if m:
            roi, season, sensor_grp, scene, patch, modality = m.groups()
            pair_key = f"{roi}_{season}_{sensor_grp}_{scene}_{patch}"
            mod = modality.upper()
            if mod == "SAR":
                sar_map[pair_key] = idx
            else:
                opt_map[pair_key] = idx
                seasons[season.lower()] += 1
                rois[roi] += 1
                scenes[f"{roi}_{season.lower()}_s{scene}"] += 1
        else:
            unmatched.append(name)

    paired_keys = sorted(set(sar_map.keys()) & set(opt_map.keys()))
    sar_only = len(sar_map) - len(paired_keys)
    opt_only = len(opt_map) - len(paired_keys)

    print(f"\n[2] METADATA & PAIRING AUDIT")
    print(f"  Total entries       : {len(names)}")
    print(f"  Matched SAR-OPT     : {len(paired_keys)} exact pairs ({len(paired_keys)*2} images)")
    print(f"  Unpaired SAR / OPT  : {sar_only} / {opt_only}")
    print(f"  Non-SEN12MS names   : {len(unmatched)}")
    if unmatched:
        print(f"  Sample unmatched    : {unmatched[:5]}")

    print(f"\n  Seasons distribution (pairs) : {dict(seasons)}")
    print(f"  Unique ROIs ({len(rois)})             : {dict(rois.most_common(15))}")
    print(f"  Unique (ROI, Season, Scene)  : {len(scenes)} groups")

    if len(paired_keys) == 0:
        print("\n❌ No exact SAR-OPT pairs found. Check filename pattern.")
        return

    # 3. Build Aligned Pair Arrays
    sar_indices = [sar_map[k] for k in paired_keys]
    opt_indices = [opt_map[k] for k in paired_keys]
    sar_vecs = vectors[sar_indices]
    opt_vecs = vectors[opt_indices]

    print(f"\n[3] ZERO-SHOT RETRIEVAL BENCHMARK (Full {len(paired_keys)} pairs)")
    print("-" * 95)
    evaluate_retrieval(sar_vecs, opt_vecs, use_cosine=False, label="SAR -> OPT (Raw L2)")
    evaluate_retrieval(sar_vecs, opt_vecs, use_cosine=True,  label="SAR -> OPT (Cosine / IP)")
    print("-" * 95)
    evaluate_retrieval(opt_vecs, sar_vecs, use_cosine=False, label="OPT -> SAR (Raw L2)")
    evaluate_retrieval(opt_vecs, sar_vecs, use_cosine=True,  label="OPT -> SAR (Cosine / IP)")
    print("=" * 95)


if __name__ == "__main__":
    main()
