import json
import os
import re
from collections import Counter

import numpy as np

VEC_PATH = "database_vectors.npy"
NAME_PATH = "database_names.npy"
SPLIT_PATH = "data/splits.json"
OUT_DIR = "data"

FILENAME_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)_(SAR|OPT)\.\w+$",
    re.IGNORECASE,
)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    vectors = np.load(VEC_PATH).astype(np.float32)
    names = np.load(NAME_PATH)

    with open(SPLIT_PATH, "r", encoding="utf-8") as f:
        split_info = json.load(f)
    val_scenes = set(split_info["val_scenes"])

    sar_entries = {}
    opt_entries = {}

    for idx, raw_name in enumerate(names):
        fname = str(raw_name).strip()
        m = FILENAME_RE.match(fname)
        if not m:
            continue
        roi, season, sensor_grp, scene, patch, modality = m.groups()
        pair_key = f"{roi}_{season}_{sensor_grp}_{scene}_{patch}"
        scene_id = f"{roi}_{season.lower()}_s{scene}"
        entry = {
            "idx": idx,
            "filename": fname,
            "roi": roi,
            "season": season.lower(),
            "scene": scene_id,
            "patch": patch,
            "split": "val" if scene_id in val_scenes else "train",
        }
        if modality.upper() == "SAR":
            sar_entries[pair_key] = entry
        else:
            opt_entries[pair_key] = entry

    paired_keys = sorted(set(sar_entries.keys()) & set(opt_entries.keys()))
    assert len(paired_keys) > 0, "No matched SAR-OPT pairs found."

    pairs_meta = {}
    opt_vectors = np.zeros((len(paired_keys), vectors.shape[1]), dtype=np.float32)

    season_counts = Counter()
    roi_counts = Counter()
    split_counts = Counter()

    for i, key in enumerate(paired_keys):
        s = sar_entries[key]
        o = opt_entries[key]

        pairs_meta[key] = {
            "pair_key": key,
            "roi": o["roi"],
            "season": o["season"],
            "scene": o["scene"],
            "patch": o["patch"],
            "split": o["split"],
            "sar_file": s["filename"],
            "opt_file": o["filename"],
        }

        vec = vectors[o["idx"]]
        norm = np.linalg.norm(vec)
        opt_vectors[i] = vec / (norm + 1e-12)

        season_counts[o["season"]] += 1
        roi_counts[o["roi"]] += 1
        split_counts[o["split"]] += 1

    metadata_payload = {
        "total_pairs": len(paired_keys),
        "total_images": len(paired_keys) * 2,
        "embed_dim": int(vectors.shape[1]),
        "seasons": dict(season_counts),
        "rois": dict(roi_counts),
        "splits": dict(split_counts),
        "val_scenes": sorted(val_scenes),
        "pairs": pairs_meta,
    }

    meta_path = os.path.join(OUT_DIR, "metadata.json")
    vec_out = os.path.join(OUT_DIR, "semantic_opt_vectors.npy")
    key_out = os.path.join(OUT_DIR, "semantic_opt_keys.npy")

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata_payload, f)
    np.save(vec_out, opt_vectors)
    np.save(key_out, np.array(paired_keys))

    norms = np.linalg.norm(opt_vectors, axis=1)
    print(f"Saved metadata : {meta_path} ({len(paired_keys)} pairs)")
    print(f"Saved vectors  : {vec_out} shape={opt_vectors.shape}, norm_range=[{norms.min():.4f}, {norms.max():.4f}]")
    print(f"Saved keys     : {key_out}")
    print(f"Splits         : {dict(split_counts)} | Seasons: {dict(season_counts)} | ROIs: {dict(roi_counts)}")


if __name__ == "__main__":
    main()
