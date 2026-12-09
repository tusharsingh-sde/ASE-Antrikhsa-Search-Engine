import json
import random
import re
import time
from collections.abc import Callable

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


def parse_pair_key_and_modality(filename: str) -> tuple[str | None, str | None]:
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


def _gallery_url(filename: str) -> str:
    """Resolve a gallery tile filename against local mount or CDN base URL."""
    base = settings.GALLERY_BASE_URL.rstrip("/")
    return f"{base}/{filename}"


class RetrievalSpace:
    """Single-copy FAISS IndexFlatIP store with unified IDSelectorArray filtering."""

    def __init__(self, vectors: np.ndarray, keys: np.ndarray, pairs_meta: dict):
        vecs = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

        self.keys = [str(k) for k in keys]
        self.key_to_pos = {k: i for i, k in enumerate(self.keys)}
        self.seasons = np.array([pairs_meta[k]["season"] for k in self.keys])
        self.rois = np.array([pairs_meta[k]["roi"] for k in self.keys])
        self.splits = np.array([pairs_meta[k]["split"] for k in self.keys])

    def get_vector(self, key: str) -> np.ndarray | None:
        pos = self.key_to_pos.get(key)
        if pos is None:
            return None
        return self.index.reconstruct(pos)

    def search(
        self,
        query_vec: np.ndarray,
        top_k: int,
        season: str | None = None,
        roi: str | None = None,
        split: str | None = None,
        exclude_key: str | None = None,
        gt_key: str | None = None,
    ) -> tuple[list[tuple[str, float]], int, int | None]:
        q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
        faiss.normalize_L2(q)

        ex_pos = self.key_to_pos.get(exclude_key) if exclude_key else None
        has_filter = any((season, roi, split)) or ex_pos is not None

        mask: np.ndarray | None = None
        params: faiss.SearchParameters | None = None
        if has_filter:
            mask = np.ones(len(self.keys), dtype=bool)
            if season:
                mask &= self.seasons == season.lower()
            if roi:
                mask &= self.rois == roi
            if split:
                mask &= self.splits == split.lower()
            if ex_pos is not None:
                mask[ex_pos] = False
            valid_ids = np.flatnonzero(mask).astype(np.int64)
            total_candidates = len(valid_ids)
            if total_candidates == 0:
                return [], 0, None
            params = faiss.SearchParameters(sel=faiss.IDSelectorArray(valid_ids))
        else:
            total_candidates = len(self.keys)
            if total_candidates == 0:
                return [], 0, None

        k_eff = min(top_k, total_candidates)
        scores, idxs = self.index.search(q, k_eff, params=params)
        results = [
            (self.keys[int(idx)], float(score))
            for score, idx in zip(scores[0], idxs[0])
            if idx >= 0
        ]

        gt_rank: int | None = None
        if gt_key and gt_key in self.key_to_pos:
            gt_pos = self.key_to_pos[gt_key]
            if mask is None or bool(mask[gt_pos]):
                hit = np.where(idxs[0] == gt_pos)[0]
                if len(hit) > 0:
                    gt_rank = int(np.sum(scores[0] > float(scores[0][hit[0]]))) + 1
                else:
                    gt_score = float(self.index.reconstruct(gt_pos) @ q[0])
                    _, d_rs, _ = self.index.range_search(
                        q, gt_score - 1e-6, params=params
                    )
                    gt_rank = int(np.sum(d_rs > gt_score)) + 1

        return results, total_candidates, gt_rank


class AntrikshaEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.metadata: dict = {}
        self.pairs: dict = {}

        self.remoteclip: RemoteCLIPEncoder | None = None
        self.semantic_opt: RetrievalSpace | None = None

        self.dual_convnext: DualConvNeXtEncoder | None = None
        self.struct_sar: RetrievalSpace | None = None
        self.struct_opt: RetrievalSpace | None = None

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
            print("[ASE] INFO: Structural Dual-ConvNeXt artifacts not present yet.")

    def _build_items(
        self,
        raw_results: list[tuple[str, float]],
        target_modality: str,
        gt_key: str | None = None,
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
                    image_url=_gallery_url(fname),
                    paired_modality=paired_mod,
                    paired_filename=paired_fname,
                    paired_image_url=_gallery_url(paired_fname),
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

    def _run_structural_search(
        self,
        encode_fn: Callable[[], np.ndarray],
        q_mod: str,
        retrieval_mode: str,
        top_k: int,
        season: str | None,
        roi: str | None,
        split: str | None,
        gt_key: str | None,
        exclude_self: bool,
    ) -> SearchResponse:
        if not self.structural_ready:
            raise LookupError("Structural cross-modal engine is unavailable.")

        is_cross = retrieval_mode == "cross_modal"
        target_mod = ("OPT" if q_mod == "SAR" else "SAR") if is_cross else q_mod
        exclude_key = gt_key if (not is_cross and exclude_self) else None
        cross_gt_key = gt_key if is_cross else None

        t0 = time.perf_counter()
        q_vec = encode_fn()
        t1 = time.perf_counter()

        target_space = self.struct_sar if target_mod == "SAR" else self.struct_opt
        raw_results, total_candidates, gt_rank = target_space.search(
            q_vec,
            top_k=top_k,
            season=season,
            roi=roi,
            split=split,
            exclude_key=exclude_key,
            gt_key=cross_gt_key,
        )
        t2 = time.perf_counter()

        gt_url = None
        if cross_gt_key and cross_gt_key in self.pairs:
            gt_file = (
                self.pairs[cross_gt_key]["opt_file"]
                if target_mod == "OPT"
                else self.pairs[cross_gt_key]["sar_file"]
            )
            gt_url = _gallery_url(gt_file)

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
                raw_results, target_modality=target_mod, gt_key=cross_gt_key
            ),
        )

    def search_text(
        self,
        query: str,
        top_k: int = 6,
        season: str | None = None,
        roi: str | None = None,
        split: str | None = None,
    ) -> SearchResponse:
        if not self.semantic_ready:
            raise RuntimeError("Semantic search engine is unavailable.")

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
        season: str | None = None,
        roi: str | None = None,
        split: str | None = None,
        exclude_self: bool = True,
    ) -> SearchResponse:
        detected_key, detected_mod = parse_pair_key_and_modality(filename)
        q_mod = (
            query_modality.upper()
            if query_modality.upper() in ("SAR", "OPT")
            else (detected_mod or "OPT")
        )
        gt_key = detected_key if (detected_key and detected_key in self.pairs) else None

        def _encode() -> np.ndarray:
            return (
                self.dual_convnext.encode_sar(image)
                if q_mod == "SAR"
                else self.dual_convnext.encode_opt(image)
            )

        return self._run_structural_search(
            encode_fn=_encode,
            q_mod=q_mod,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            season=season,
            roi=roi,
            split=split,
            gt_key=gt_key,
            exclude_self=exclude_self,
        )

    def search_sample(
        self,
        pair_key: str,
        query_modality: str = "SAR",
        retrieval_mode: str = "cross_modal",
        top_k: int = 6,
        season: str | None = None,
        roi: str | None = None,
        split: str | None = None,
        live_encode: bool = False,
        exclude_self: bool = True,
    ) -> SearchResponse:
        if pair_key not in self.pairs:
            raise KeyError(pair_key)
        if not self.structural_ready:
            raise LookupError("Structural cross-modal engine is unavailable.")

        q_mod = query_modality.upper()
        meta = self.pairs[pair_key]
        fname = meta["sar_file"] if q_mod == "SAR" else meta["opt_file"]

        def _encode() -> np.ndarray:
            if not live_encode:
                source_space = self.struct_sar if q_mod == "SAR" else self.struct_opt
                cached = source_space.get_vector(pair_key)
                if cached is not None:
                    return cached
            img_path = settings.GALLERY_DIR / fname
            if not img_path.exists():
                raise FileNotFoundError(fname)
            with Image.open(img_path) as raw_img:
                image = raw_img.convert("RGB")
            return (
                self.dual_convnext.encode_sar(image)
                if q_mod == "SAR"
                else self.dual_convnext.encode_opt(image)
            )

        return self._run_structural_search(
            encode_fn=_encode,
            q_mod=q_mod,
            retrieval_mode=retrieval_mode,
            top_k=top_k,
            season=season,
            roi=roi,
            split=split,
            gt_key=pair_key,
            exclude_self=exclude_self,
        )

    def get_samples(
        self, split: str = "val", count: int = 8, season: str | None = None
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
                sar_url=_gallery_url(m["sar_file"]),
                opt_url=_gallery_url(m["opt_file"]),
            )
            for m in chosen
        ]


engine = AntrikshaEngine()
