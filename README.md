# Antriksha Search Engine (ASE) — v2

**Dual-Space Cross-Modal Satellite Image Retrieval Engine (`SAR ↔ Optical` & `Text → Optical`)**

ASE is a FastAPI + FAISS retrieval engine built on 15,999 paired Synthetic Aperture Radar (SAR) and Optical satellite patches (31,998 images) from SEN12MS. It decouples high-level semantic search from fine-grained cross-sensor matching using two dedicated L2-normalized 512-D vector spaces:

1. **Semantic Space (`Text → Optical`)** — Frozen **RemoteCLIP (ViT-B/32)** vision-language embeddings indexed in exact `FAISS IndexFlatIP`.
2. **Structural Space (`SAR ↔ Optical`)** — A **Symmetric Dual ConvNeXt-Tiny** encoder (`256×256` native resolution) trained with Symmetric InfoNCE contrastive loss to align radar backscatter geometry with optical imagery.

---

## Why Dual-Space? (Engineering Motivation)

Evaluating zero-shot RemoteCLIP (ViT-B/32) on exact SEN12MS pairs exposed two failure modes that cannot be solved by simple prompt engineering or index bifurcation alone:

1. **Severe Modality Gap:** Zero-shot `SAR → OPT` retrieval achieved **0.09% R@1** on unseen validation scenes—near random chance—with wrong top-1 matches scoring higher cosine similarity (`0.697`) than true pairs (`0.583`).
2. **Optical Target Semantic Collapse:** Training a ConvNeXt-Tiny SAR encoder against frozen RemoteCLIP optical embeddings improved R@1 by ~18x (`1.61%`), but plateaued because ViT-B/32's coarse `32×32` patches collapse visually distinct terrain tiles (e.g., different road/field layouts within the same region) into nearly identical semantic vectors.

Decoupling the system preserves RemoteCLIP's strong vision-language alignment for natural-language queries while letting a dedicated symmetric ConvNeXt-Tiny pair learn fine-grained structural correspondence between SAR and Optical sensors.

---

## System Architecture

```text
                             ┌──────────────────────────────────────────┐
                             │         FastAPI Service (ASGI)           │
                             │      backend/app/main.py (lifespan)      │
                             └────────────────────┬─────────────────────┘
                                                  │
                     ┌────────────────────────────┴────────────────────────────┐
                     ▼                                                         ▼
       POST /api/search/text                                   POST /api/search/image & /sample
       ┌──────────────────────────┐                            ┌──────────────────────────────┐
       │   RemoteCLIP ViT-B/32    │                            │   Symmetric Dual ConvNeXt    │
       │   (Text Encoder, 512-D)  │                            │  (SAR / OPT Branches, 512-D) │
       └─────────────┬────────────┘                            └──────────────┬───────────────┘
                     │ L2-Normalized                                          │ L2-Normalized
                     ▼                                                        ▼
       ┌──────────────────────────┐                            ┌──────────────────────────────┐
       │  FAISS IndexFlatIP (OPT) │                            │  FAISS IndexFlatIP (SAR/OPT) │
       │   15,999 Optical Vectors │                            │   15,999 Paired SAR & OPT    │
       └─────────────┬────────────┘                            └──────────────┬───────────────┘
                     └────────────────────────────┬────────────────────────────┘
                                                  ▼
                      Metadata Filtering (ROI / Season / Split) + Ground-Truth Rank
                                    + Static Gallery (/gallery/*.png)
```

---

## Evaluation & Benchmarks

### Leakage-Free Split Protocol
Random patch-level splits leak spatial context across adjacent tiles from the same satellite sweep. All models were evaluated using a strict **scene-disjoint split** across the 30 `(ROI, Season, Scene)` groups in the dataset:

| Split | Scenes | Paired Patches | Images | Share |
|---|---:|---:|---:|---:|
| **Train** | 26 scenes | 12,641 | 25,282 | 79.0% |
| **Validation (Unseen)** | 4 scenes (`s145`, `s67`, `s71`, `s72`) | 3,358 | 6,716 | 21.0% |
| **Total** | **30 scenes** | **15,999** | **31,998** | **100%** |

### Cross-Modal Ablation Progression (3,358 Unseen Validation Pairs)

All metrics are exact nearest-neighbor cosine retrieval (`IndexFlatIP`) on the locked unseen validation split (`data/splits.json`):

| Stage / Model | Direction | R@1 | R@5 | R@10 | R@50 | MRR@50 | True / Top-1 Sim |
|---|---|---:|---:|---:|---:|---:|---:|
| **Zero-Shot RemoteCLIP (ViT-B/32)** | `SAR → OPT` | 0.09% | 0.51% | 0.74% | 3.48% | 0.0038 | 0.583 / 0.697 |
| **Step 2A: Frozen-Space Residual MLP Adapter** | `SAR → OPT` | 0.54% | 2.44% | 3.93% | 11.88% | 0.0171 | 0.255 / 0.395 |
| **Step 2B: ConvNeXt-Tiny → Frozen RemoteCLIP** | `SAR → OPT` | 1.61% | 4.05% | 5.78% | 16.50% | 0.0316 | 0.234 / 0.333 |
| **Step 2C: Symmetric Dual ConvNeXt-Tiny** *(Ep 16)* | `SAR → OPT` | **2.14%** | **6.94%** | **11.35%** | **25.49%** | **0.0505** | **0.853 / 0.916** |
| **Step 2C: Symmetric Dual ConvNeXt-Tiny** *(Ep 16)* | `OPT → SAR` | **2.17%** | **6.67%** | **10.51%** | **25.49%** | **0.0490** | **0.853 / 0.917** |

> **Key Results:** **~24x R@1**, **~15x R@10**, and **~13x MRR@50** improvement over zero-shot RemoteCLIP on completely unseen geographic scenes, with full epoch telemetry stored in `data/benchmark_step2c.json`.

### Training Details (Step 2C)
* **Backbone:** `convnext_tiny.fb_in22k_ft_in1k` (separate SAR and Optical branches, stochastic depth `0.2`, gradient checkpointing, 512-D normalized projection heads)
* **Loss:** Symmetric InfoNCE with learnable CLIP-style logit scale
* **Regularization:** Synchronized D4 dihedral augmentations (H/V flips, 90° rotations, identical-coordinate `RandomResizedCrop 0.75–1.0`) + independent SAR multiplicative speckle / brightness jitter and Optical color jitter
* **Optimization:** AdamW (`backbone_lr=1e-4`, `head_lr=1e-3`, `weight_decay=2e-2`), cosine schedule with 2-epoch warmup, FP16 AMP on Tesla T4

---

## API Reference

Interactive OpenAPI / Swagger docs are served automatically at `GET /docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime device, engine readiness flags, and gallery mount status |
| `GET` | `/api/stats` | Dataset counts, ROI/season/split distributions, and Step 2C benchmarks |
| `GET` | `/api/samples` | Fetch random SAR–Optical pairs (`split=val\|train\|all`, `season`, `count`) |
| `POST` | `/api/search/text` | Natural-language search over Optical imagery (`RemoteCLIP`) with metadata filters |
| `POST` | `/api/search/image` | Upload a SAR or Optical image for `cross_modal` or `same_modal` retrieval |
| `POST` | `/api/search/sample` | 1-click search using an indexed `pair_key` with live `ground_truth_rank` calculation |
| `GET` | `/gallery/{filename}` | Static image serving for SAR/Optical PNG patches |

### Observed CPU Latency (Intel Core i5-12500H, Exact IndexFlatIP over 15,999 vectors)
* **`TEXT → OPT`:** `~146 ms` encode · `~8 ms` FAISS search · **`~154 ms` total**
* **`SAR → OPT`:** `~168 ms` encode · `~12 ms` FAISS search · **`~180 ms` total**

### Example Requests

**Text → Optical Search**
```bash
curl -X POST http://127.0.0.1:8000/api/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "query": "river winding through dense forest",
    "top_k": 6,
    "split": "val"
  }'
```

**1-Click Cross-Modal Sample Search (`SAR → OPT`)**
```bash
curl -X POST "http://127.0.0.1:8000/api/search/sample?pair_key=ROIs1970_fall_s1_72_p68&query_modality=SAR&retrieval_mode=cross_modal&top_k=5"
```

---

## Project Structure

```text
ASE/
├── backend/
│   ├── requirements.txt            # FastAPI, PyTorch, timm, CLIP, FAISS dependencies
│   └── app/
│       ├── main.py                 # FastAPI app, lifespan preloading, REST routes
│       ├── config.py               # Path & CORS environment configuration
│       ├── schemas.py              # Pydantic v2 request/response contracts
│       └── services/
│           ├── encoders.py         # RemoteCLIP + DualConvNeXt-Tiny wrappers
│           └── engine.py           # Dual-Space FAISS IndexFlatIP & metadata filtering
├── data/
│   ├── benchmark_step2c.json       # Full Step 2C epoch-wise unseen validation metrics
│   ├── splits.json                 # Locked 26-train / 4-val scene split manifest
│   ├── metadata.json               # (git-ignored) Parsed SEN12MS pair metadata
│   ├── semantic_opt_*.npy          # (git-ignored) Normalized RemoteCLIP Optical index
│   └── struct_*.npy                # (git-ignored) Normalized Dual-ConvNeXt SAR/OPT indexes
├── scripts/
│   ├── prepare_v2_data.py          # Generates metadata.json & normalized semantic index
│   ├── eval_baseline.py            # Zero-shot L2 vs Cosine retrieval benchmark script
│   ├── split.py                    # Splits stitched Kaggle 2:1 SAR|OPT images
│   └── smoke_test.py               # End-to-end 6-point API & static gallery verification
├── models/                         # (git-ignored) Model checkpoints
│   ├── RemoteCLIP-ViT-B-32.pt
│   └── dual_convnext_best.pt
└── dataset/
    └── gallery/                    # (git-ignored) 31,998 SAR & Optical PNG patches
```

---

## Local Setup

### Prerequisites
* Python `3.10`–`3.12` (tested on `3.12.10`)
* ~2.5 GB disk space for checkpoints, indexes, and image gallery

### 1. Clone & Install Backend Dependencies
```bash
git clone https://github.com/tusharsingh-sde/ASE-Antrikhsa-Search-Engine.git
cd ASE-Antrikhsa-Search-Engine
pip install -r backend/requirements.txt
```

### 2. Place Model Weights & Dataset Artifacts
Large binary artifacts are excluded from Git:

* **RemoteCLIP Weights:** Download `RemoteCLIP-ViT-B-32.pt` from [ChenDelong1999/RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) → place at `models/RemoteCLIP-ViT-B-32.pt`.
* **Dual ConvNeXt-Tiny Checkpoint:** Place the trained Step 2C checkpoint at `models/dual_convnext_best.pt` and exported structural arrays (`struct_sar_vectors.npy`, `struct_opt_vectors.npy`, `struct_keys.npy`) inside `data/`.
* **Image Gallery:** Download the [SEN12MS Paired Gallery Archive](https://drive.google.com/file/d/1nrXonG05ZwLpaSLzCyCR_o5QKN6jChov/view?usp=sharing) and extract the PNGs into `dataset/gallery/`.

If starting from raw stitched 2:1 Kaggle images, split them first:
```bash
python scripts/split.py
python scripts/prepare_v2_data.py
```

### 3. Run the FastAPI Server
```bash
uvicorn app.main:app --app-dir backend --reload --port 8000
```

Expected startup sequence:
* Semantic RemoteCLIP engine loads `15,999` Optical vectors.
* Structural Dual-ConvNeXt engine automatically activates if `models/dual_convnext_best.pt` and `data/struct_*.npy` are present (otherwise falls back cleanly to Semantic-only mode).

### 4. Verify with Smoke Test
```bash
python scripts/smoke_test.py
```

---

## Environment Configuration

All backend paths and CORS origins can be overridden via environment variables (`backend/app/config.py`):

| Variable | Default | Description |
|---|---|---|
| `ASE_ROOT_DIR` | Repository root | Base path for resolving `data/`, `models/`, and `dataset/` |
| `DATA_DIR` | `<root>/data` | Directory containing `metadata.json` and `.npy` indexes |
| `MODELS_DIR` | `<root>/models` | Directory containing `.pt` checkpoints |
| `GALLERY_DIR` | `<root>/dataset/gallery` | Directory mounted at `/gallery` for PNG serving |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173` | Comma-separated CORS allowlist |

---

## Roadmap

* [x] Scene-disjoint evaluation pipeline & zero-shot RemoteCLIP audit
* [x] Symmetric Dual ConvNeXt-Tiny training & full 31,998-image structural index export
* [x] FastAPI dual-space backend with metadata filters, split latency telemetry, and ground-truth rank verification
* [ ] **Next:** Geospatial Dark UI (React / Next.js + Tailwind) with side-by-side SAR/Optical inspection and 1-click unseen-val demo mode
* [ ] Containerized deployment (`Dockerfile` + cloud object storage / curated demo gallery)

---

## License & Author

Released under the [MIT License](LICENSE).

Built by **Tushar Singh** ([@tusharsingh-sde](https://github.com/tusharsingh-sde)).
