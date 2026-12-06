import json
import random
import re
import time
from typing import Optional

import faiss
import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.schemas import (
    LatencyBreakdown,
    SamplePair,
    SearchResponse,
    SearchResultItem,
)
from app.services.encoders import DualConvNeXtEncoder, RemoteCLIPEncoder

FILENAME_RE = re.compile(
    r"^(ROIs\d+)_([a-zA-Z]+)_([a-zA-Z0-9]+)_(\d+)_(p\d+)_(SAR|OPT)\.\w+$",
    re.IGNORECASE,
)


def parse_pair_key_and_modality(filename: str) -> tuple[Optional[str], Optional[str]]:
    m = FILENAME_RE.match(filename.strip())
    if m:
        roi, season, sgrp, scene, patch, mod = m.groups()
        return f"{roi}_{season}_{sgrp}_{scene}_{patch}", mod.upper()
    upper = filename.upper()
    if "SAR" in upper:
        return None, "SAR"
    if "OPT" in upper:
        return None, "OPT"
    return None, None


class RetrievalSpace:
    """Holds normalized vectors, exact FAISS IndexFlatIP, and fast filter masks."""

    def __init__(self, vectors: np.ndarray, keys: np.ndarray, pairs_meta: dict):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(self.vectors)
        self.keys = [str(k) for k in keys]
        self.key_to_pos = {k: i for i, k in enumerate(self.keys)}

        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)

        self.seasons = np.array([pairs_meta[k]["season"] for k in self.keys])
        self.rois = np.array([pairs_meta[k]["roi"] for k in self.keys])
        self.splits = np.array([pairs_meta[k]["split"] for k in self.keys])

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int,
        season: Optional[str] = None,
        roi: Optional[str] = None,
        split: Optional[str] = None,
        exclude_key: Optional[str] = None,
        gt_key: Optional[str] = None,
    ) -> tuple[list[tuple[str, float]], int, Optional[int]]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)

        has_filter = any([season, roi, split])
        gt_rank: Optional[int] = None

        if not has_filter:
            total_candidates = len(self.keys)
            fetch_k = min(total_candidates, top_k + (1 if exclude_key else 0))
            scores, idxs = self.index.search(q, fetch_k)

            results = []
            for score, idx in zip(scores[0], idxs[0]):
                if idx < 0:
                    continue
                k = self.keys[idx]
                if exclude_key and k == exclude_key:
                    continue
                results.append((k, float(score)))
                if len(results) >= top_k:
                    break

            if gt_key and gt_key in self.key_to_pos:
                gt_pos = self.key_to_pos[gt_key]
                gt_score = float(self.vectors[gt_pos] @ q[0])
                all_scores = self.vectors @ q[0]
                if exclude_key and exclude_key in self.key_to_pos:
                    all_scores[self.key_to_pos[exclude_key]] = -2.0
                gt_rank = int(np.sum(all_scores > gt_score)) + 1

            return results, total_candidates, gt_rank

        mask = np.ones(len(self.keys), dtype=bool)
        if season:
            mask &= self.seasons == season.lower()
        if roi:
            mask &= self.rois == roi
        if split:
            mask &= self.splits == split.lower()

        valid_ids = np.flatnonzero(mask)
        if exclude_key and exclude_key in self.key_to_pos:
            ex_pos = self.key_to_pos[exclude_key]
            valid_ids = valid_ids[valid_ids != ex_pos]

        total_candidates = int(len(valid_ids))
        if total_candidates == 0:
            return [], 0, None

        sub_scores = self.vectors[valid_ids] @ q[0]
        k_eff = min(top_k, total_candidates)
        if k_eff < total_candidates:
            part = np.argpartition(-sub_scores, k_eff - 1)[:k_eff]
            order = part[np.argsort(-sub_scores[part])]
        else:
            order = np.argsort(-sub_scores)

        results = [(self.keys[valid_ids[i]], float(sub_scores[i])) for i in order]

        if gt_key and gt_key in self.key_to_pos:
            gt_pos = self.key_to_pos[gt_key]
            loc = np.where(valid_ids == gt_pos)[0]
            if len(loc) > 0:
                gt_score = float(sub_scores[loc[0]])
                gt_rank = int(np.sum(sub_scores > gt_score)) + 1

        return results, total_candidates, gt_rank


class AntrikshaEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata: dict = {}
        self.pairs: dict = {}

        self.remoteclip: Optional[RemoteCLIPEncoder] = None
        self.semantic_opt: Optional[RetrievalSpace] = None

        self.dual_convnext: Optional[DualConvNeXtEncoder] = None
        self.struct_sar: Optional[RetrievalSpace] = None
        self.struct_opt: Optional[RetrievalSpace] = None

    @property
    def semantic_ready(self) -> bool:
        return self.remoteclip is not None and self.semantic_opt is not None

    @property
    def structural_ready(self) -> bool:
        return (
            self.dual_convnext is not None
            and self.struct_sar is not None
            and self.struct_opt is not None
        )

    def load(self):
        if not settings.METADATA_PATH.exists():
            raise RuntimeError(
                f"Missing {settings.METADATA_PATH}. Run scripts/prepare_v2_data.py first."
            )

        with open(settings.METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        self.pairs = self.metadata["pairs"]

        # 1. Semantic Space (RemoteCLIP ViT-B/32)
        if (
            settings.REMOTECLIP_WEIGHTS.exists()
            and settings.SEMANTIC_OPT_VECS.exists()
            and settings.SEMANTIC_OPT_KEYS.exists()
        ):
            print(f"[ASE] Loading RemoteCLIP on {self.device}...")
            self.remoteclip = RemoteCLIPEncoder(settings.REMOTECLIP_WEIGHTS, self.device)
            self.semantic_opt = RetrievalSpace(
                np.load(settings.SEMANTIC_OPT_VECS),
                np.load(settings.SEMANTIC_OPT_KEYS),
                self.pairs,
            )
            print(f"[ASE] Semantic index ready: {len(self.semantic_opt.keys)} OPT vectors.")
        else:
            print("[ASE] WARNING: Semantic RemoteCLIP artifacts missing.")

        # 2. Structural Space (Dual ConvNeXt-Tiny — auto-activates once Step 2C artifacts exist)
        if (
            settings.DUAL_CONVNEXT_WEIGHTS.exists()
            and settings.STRUCT_SAR_VECS.exists()
            and settings.STRUCT_OPT_VECS.exists()
            and settings.STRUCT_KEYS.exists()
        ):
            print(f"[ASE] Loading Dual ConvNeXt-Tiny on {self.device}...")
            self.dual_convnext = DualConvNeXtEncoder(
                settings.DUAL_CONVNEXT_WEIGHTS, self.device
            )
            s_keys = np.load(settings.STRUCT_KEYS)
            self.struct_sar = RetrievalSpace(
                np.load(settings.STRUCT_SAR_VECS), s_keys, self.pairs
            )
            self.struct_opt = RetrievalSpace(
                np.load(settings.STRUCT_OPT_VECS), s_keys, self.pairs
            )
            print(f"[ASE] Structural indexes ready: {len(s_keys)} SAR & OPT pairs.")
        else:
            print(
                "[ASE] INFO: Structural Dual-ConvNeXt artifacts not present yet "
                "(Text->Image active; SAR<->OPT will auto-enable after Step 2C)."
            )

    def _build_items(
        self,
        raw_results: list[tuple[str, float]],
        target_modality: str,
        gt_key: Optional[str] = None,
    ) -> list[SearchResultItem]:
        items = []
        paired_mod = "OPT" if target_modality == "SAR" else "SAR"
        for rank, (key, sim) in enumerate(raw_results, start=1):
            meta = self.pairs[key]
            fname = meta["sar_file"] if target_modality == "SAR" else meta["opt_file"]
            paired_fname = (
                meta["opt_file"] if target_modality == "SAR" else meta["sar_file"]
            )
            items.append(
                SearchResultItem(
                    rank=rank,
                    pair_key=key,
                    modality=target_modality,
                    filename=fname,
                    image_url=f"/gallery/{fname}",
                    paired_modality=paired_mod,
                    paired_filename=paired_fname,
                    paired_image_url=f"/gallery/{paired_fname}",
                    similarity=round(sim, 4),
                    roi=meta["roi"],
                    season=meta["season"],
                    scene=meta["scene"],
                    patch=meta["patch"],
                    split=meta["split"],
                    is_ground_truth=(gt_key is not None and key == gt_key),
                )
            )
        return items

    def search_text(
        self,
        query: str,
        top_k: int = 6,
        season: Optional[str] = None,
        roi: Optional[str] = None,
        split: Optional[str] = None,
    ) -> SearchResponse:
        if not self.semantic_ready:
            raise RuntimeError("Semantic RemoteCLIP engine is not loaded.")

        t0 = time.perf_counter()
        q_vec = self.remoteclip.encode_text(query)
        t1 = time.perf_counter()

        raw_results, total_candidates, _ = self.semantic_opt.search(
            q_vec, top_k=top_k, season=season, roi=roi, split=split
        )
        t2 = time.perf_counter()

        return SearchResponse(
            engine="semantic_remoteclip",
            route="TEXT → OPT",
            query_modality="TEXT",
            target_modality="OPT",
            total_candidates=total_candidates,
            latency=LatencyBreakdown(
                encode_ms=round((t1 - t0) * 1000, 2),
                search_ms=round((t2 - t1) * 1000, 2),
                total_ms=round((t2 - t0) * 1000, 2),
            ),
            results=self._build_items(raw_results, target_modality="OPT"),
        )

    def search_image(
        self,
        image: Image.Image,
        filename: str,
        query_modality: str = "auto",
        retrieval_mode: str = "cross_modal",
        top_k: int = 6,
        season: Optional[str] = None,
        roi: Optional[str] = None,
        split: Optional[str] = None,
        exclude_self: bool = True,
    ) -> SearchResponse:
        detected_key, detected_mod = parse_pair_key_and_modality(filename)
        q_mod = (
            query_modality.upper()
            if query_modality.upper() in ("SAR", "OPT")
            else (detected_mod or "OPT")
        )
        is_cross = retrieval_mode == "cross_modal"
        target_mod = ("OPT" if q_mod == "SAR" else "SAR") if is_cross else q_mod

        gt_key = detected_key if (detected_key and detected_key in self.pairs) else None
        exclude_key = gt_key if (not is_cross and exclude_self) else None

        # Structural Dual-ConvNeXt path (primary for all SAR/OPT image retrieval)
        if self.structural_ready:
            t0 = time.perf_counter()
            q_vec = (
                self.dual_convnext.encode_sar(image)
                if q_mod == "SAR"
                else self.dual_convnext.encode_opt(image)
            )
            t1 = time.perf_counter()

            target_space = self.struct_sar if target_mod == "SAR" else self.struct_opt
            raw_results, total_candidates, gt_rank = target_space.search(
                q_vec,
                top_k=top_k,
                season=season,
                roi=roi,
                split=split,
                exclude_key=exclude_key,
                gt_key=gt_key if is_cross else None,
            )
            t2 = time.perf_counter()

            gt_url = None
            if gt_key and is_cross:
                gt_file = (
                    self.pairs[gt_key]["opt_file"]
                    if target_mod == "OPT"
                    else self.pairs[gt_key]["sar_file"]
                )
                gt_url = f"/gallery/{gt_file}"

            return SearchResponse(
                engine="structural_dual_convnext",
                route=f"{q_mod} → {target_mod}",
                query_modality=q_mod,
                target_modality=target_mod,
                total_candidates=total_candidates,
                latency=LatencyBreakdown(
                    encode_ms=round((t1 - t0) * 1000, 2),
                    search_ms=round((t2 - t1) * 1000, 2),
                    total_ms=round((t2 - t0) * 1000, 2),
                ),
                query_pair_key=gt_key,
                ground_truth_rank=gt_rank,
                ground_truth_url=gt_url,
                results=self._build_items(
                    raw_results, target_modality=target_mod, gt_key=gt_key if is_cross else None
                ),
            )

        # Fallback: Optical -> Optical semantic search works even before Step 2C finishes
        if q_mod == "OPT" and target_mod == "OPT" and self.semantic_ready:
            t0 = time.perf_counter()
            q_vec = self.remoteclip.encode_image(image)
            t1 = time.perf_counter()

            raw_results, total_candidates, _ = self.semantic_opt.search(
                q_vec,
                top_k=top_k,
                season=season,
                roi=roi,
                split=split,
                exclude_key=exclude_key,
            )
            t2 = time.perf_counter()

            return SearchResponse(
                engine="semantic_remoteclip",
                route="OPT → OPT",
                query_modality="OPT",
                target_modality="OPT",
                total_candidates=total_candidates,
                latency=LatencyBreakdown(
                    encode_ms=round((t1 - t0) * 1000, 2),
                    search_ms=round((t2 - t1) * 1000, 2),
                    total_ms=round((t2 - t0) * 1000, 2),
                ),
                query_pair_key=gt_key,
                results=self._build_items(raw_results, target_modality="OPT"),
            )

        raise LookupError(
            "Structural Dual-ConvNeXt engine is not active yet. "
            "Place models/dual_convnext_best.pt and run scripts/build_structural_index.py."
        )

    def get_samples(
        self, split: str = "val", count: int = 8, season: Optional[str] = None
    ) -> list[SamplePair]:
        pool = [
            m
            for m in self.pairs.values()
            if (split == "all" or m["split"] == split)
            and (season is None or m["season"] == season.lower())
        ]
        if not pool:
            return []
        chosen = random.sample(pool, min(count, len(pool)))
        return [
            SamplePair(
                pair_key=m["pair_key"],
                roi=m["roi"],
                season=m["season"],
                scene=m["scene"],
                patch=m["patch"],
                split=m["split"],
                sar_file=m["sar_file"],
                opt_file=m["opt_file"],
                sar_url=f"/gallery/{m['sar_file']}",
                opt_url=f"/gallery/{m['opt_file']}",
            )
            for m in chosen
        ]


engine = AntrikshaEngine()
