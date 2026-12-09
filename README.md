<div align="center">

# Antriksha Search Engine (ASE-02)

**Dual-space cross-modal satellite image retrieval: `SAR ↔ Optical` and `Text → Optical`**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel&logoColor=white)](https://ase-antrikhsa-search-engine.vercel.app)
![Python](https://img.shields.io/badge/Python-3.10--3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-strict-3178C6?logo=typescript&logoColor=white)
![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-0467DF)
![Docker](https://img.shields.io/badge/Docker-GHCR-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

[Live Demo](https://ase-antrikhsa-search-engine.vercel.app) · [Overview](#overview) · [Why Dual-Space](#why-dual-space) · [Architecture](#architecture) · [Screenshots](#screenshots) · [Results](#results) · [Deployment](#deployment) · [Quick Start](#quick-start) · [API](#api-reference) · [Limitations](#known-limitations)

</div>

---

## Overview

ASE-02 is a full-stack geospatial retrieval engine built on **15,999 paired Synthetic Aperture Radar (SAR) and Optical patches** from [SEN12MS](https://mediatum.ub.tum.de/1474000) (31,998 images, 47,997 indexed 512-D vectors). Originally built for the Bharatiya Antariksh Hackathon, it is deployed live across Vercel, Azure Container Apps, and Azure Blob Storage.

It solves two different retrieval problems with two independent, L2-normalized FAISS vector spaces instead of forcing one embedding to do both:

| Task | Model | Index |
|---|---|---|
| **Text → Optical** (free-form semantic search) | RemoteCLIP `ViT-B/32` (frozen) | 15,999 optical vectors |
| **SAR ↔ Optical** (fine-grained structural matching) | Symmetric Dual ConvNeXt-Tiny | 31,998 structural vectors |

The UI is a minimal two-screen React + Three.js console: an orbital landing page and a search workspace with SAR | Optical split-slider result cards.

### Highlights

| | |
|---|---|
| **Live App** | [ase-antrikhsa-search-engine.vercel.app](https://ase-antrikhsa-search-engine.vercel.app) |
| **Corpus** | 15,999 paired patches · 31,998 images · 47,997 vectors |
| **SAR → OPT R@1 vs. zero-shot** | 0.09% → **2.14%** (~24×; see [reading the numbers](#reading-the-numbers)) |
| **Cached sample search** | **3.68 ms** local · **~10 ms** on Azure Container Apps CPU |
| **Cold engine boot** | **2.29 s** (down from 6.11 s) |
| **Loaded engine RSS** | **1590.9 MB** (−98.7 MB) |
| **Container image** | **1.25 GB** (`ghcr.io/tusharsingh-sde/ase-backend:v1`; 3.03 GB gallery offloaded to object storage) |
| **Quality gates** | 21/21 pytest · 0 Bandit Medium/High · 0 Ruff errors · 0 `pip-audit` findings |

---

## Why Dual-Space

Zero-shot RemoteCLIP (`ViT-B/32`) was benchmarked on unseen SEN12MS validation scenes. Two structural bottlenecks showed up that neither prompt tuning nor index separation can fix:

1. **Modality gap.** Zero-shot `SAR → OPT` scored **0.09% R@1**, near random. Wrong top-1 optical matches had *higher* cosine similarity (`0.697`) than the true pairs (`0.583`).
2. **Optical target collapse.** Training a ConvNeXt-Tiny SAR encoder against *frozen* RemoteCLIP optical embeddings lifted R@1 ~18× (`1.61%`) and then plateaued. ViT-B/32's coarse `32×32` patch grid maps visually distinct local layouts (roads, river bends, field grids) onto overlapping semantic vectors, so the target space itself is the ceiling.

**Decision:** keep RemoteCLIP where it is strong (vision-language alignment for text search) and train a symmetric dual-encoder, with a ConvNeXt-Tiny branch for each sensor, to learn pixel-aligned structure across radar backscatter and optical RGB.

---

## Architecture

```mermaid
flowchart TB
    UI["Frontend SPA (Vercel)<br/>React 18 · TypeScript · Three.js"]
    BLOB["Object Storage (Azure Blob / local /gallery)<br/>31,998 immutable PNGs · 3.03 GB"]
    API["FastAPI Backend (Azure Container Apps)<br/>5 MB cap · 16M px guard · Semaphore(2) · proxy-aware slowapi"]

    UI -->|"REST / JSON"| API
    UI -->|"Direct HTTPS image loads"| BLOB

    API -->|"POST /api/search/text"| RC["RemoteCLIP ViT-B/32<br/>local build_model · 512-D semantic space"]
    API -->|"POST /api/search/image · /sample"| DC["Symmetric Dual ConvNeXt-Tiny<br/>separate SAR and OPT branches · 256x256 · InfoNCE"]

    RC --> F1[("FAISS IndexFlatIP<br/>15,999 optical vectors")]
    DC --> F2[("FAISS IndexFlatIP<br/>31,998 structural vectors")]

    F1 --> FILT["IDSelectorArray filter: ROI · Season · Split<br/>+ exact ground-truth rank verification"]
    F2 --> FILT
```

**Design notes**

- **Exact search, no ANN.** `IndexFlatIP` over 16k–32k vectors costs 3–12 ms on CPU. Approximate indexes would trade away exactness for no real latency gain at this scale.
- **Single-copy FAISS.** Vectors are held once in memory (the source of the −98.7 MB RSS delta).
- **Filtered search via `IDSelectorArray`.** ROI, season and split filters run inside FAISS, and `ground_truth_rank` is computed with the same filter, so it stays consistent with what the user sees.
- **Bounded inference concurrency.** `asyncio.Semaphore(2)` around model calls prevents OpenMP thread starvation under concurrent requests.
- **Decoupled gallery serving.** `GALLERY_BASE_URL` defaults to `/gallery` for local dev and switches to public object storage in production, keeping the inference container small and letting the browser fetch PNGs directly with immutable caching.

---

## Frontend

React 18 · Vite · TypeScript (strict) · Tailwind CSS · Framer Motion · Three.js (`@react-three/fiber`). Two screens, `100dvh`, mobile-compatible.

| Screen | Route | What it does |
|---|---|---|
| **Orbital Landing** | `/` | Full-bleed WebGL Earth horizon with custom GLSL shaders: grazing sunlight with twilight city lights, Rayleigh limb scattering, an independent cloud sphere that parts under the radar footprint, and a procedural RISAT-style satellite projecting a volumetric C-band swath of real paired SEN12MS SAR/Optical imagery. |
| **Retrieval Workspace** | `/workspace` | Zero-sidebar search console. Segmented `Image` / `Text` routing, collapsible metadata filters (inline on desktop, bottom sheet on mobile), drag-and-drop upload plus 1-click unseen validation tiles, and large `1:1` **SAR \| Optical split-slider cards** (`touch-action: pan-y`, `SAR / 50-50 / OPT` presets) with a full-screen lightbox inspector. |
| **Docs** | in-app | Full-screen technical reference with live `/api/stats` and `/api/health` telemetry, ablation tables and `curl` examples. |

---

## Screenshots

**ASE-1 — Orbital Landing (`/`)**: Full-bleed Three.js Earth horizon with custom GLSL shaders, parting cloud layer, and RISAT-style satellite projecting a live SEN12MS SAR/Optical swath.

![ASE-1 — Orbital Landing](docs/screenshots/ASE-1.png)

**ASE-2 — Image Search (`SAR ↔ Optical`)**: Structural retrieval workspace powered by Symmetric Dual ConvNeXt-Tiny, featuring 1-click unseen validation tiles, drag-and-drop upload, metadata filters, and 1:1 SAR | Optical split-slider result cards.

![ASE-2 — Image Search](docs/screenshots/ASE-2.png)

**ASE-3 — Text Search (`Text → Optical`)**: Natural-language semantic search powered by frozen RemoteCLIP (`ViT-B/32`) over 15,999 optical patches with ROI/season/split filtering.

![ASE-3 — Text Search](docs/screenshots/ASE-3.png)

**ASE-4 — In-App Docs & Benchmarks**: Technical reference drawer displaying scene-disjoint validation metrics, cross-modal ablation results (Zero-shot vs. Step 2A/2B/2C), and training details.

![ASE-4 — In-App Docs & Benchmarks](docs/screenshots/ASE-4.png)

**ASE-5 — Vector Index & Latency Telemetry**: Live `/api/stats` and `/api/health` diagnostics showing corpus distribution, FAISS `IndexFlatIP` vector counts, and CPU search latency breakdown.

![ASE-5 — Vector Index & Latency Telemetry](docs/screenshots/ASE-5.png)

---

## Results

### Leakage-free split protocol

Random patch-level splits leak spatial context between neighbouring tiles of the same satellite pass. All training and evaluation uses a **scene-disjoint split** over the 30 `(ROI, Season, Scene)` groups.

| Split | Scenes | Paired patches | Images | Share |
|---|---:|---:|---:|---:|
| **Train** | 26 | 12,641 | 25,282 | 79.0% |
| **Validation (unseen)** | 4 (`s145`, `s67`, `s71`, `s72`) | 3,358 | 6,716 | 21.0% |
| **Total** | **30** | **15,999** | **31,998** | **100%** |

Distribution: `ROIs1970` / Fall (14,629 pairs) · `ROIs1868` / Summer (1,370 pairs). The split manifest is locked in `data/splits.json`.

### Cross-modal ablation (3,358 unseen validation pairs)

Exact nearest-neighbour cosine retrieval (`IndexFlatIP`).

| Stage | Direction | R@1 | R@5 | R@10 | R@50 | MRR@50 | True / Top-1 sim |
|---|---|---:|---:|---:|---:|---:|---:|
| Zero-shot RemoteCLIP (ViT-B/32) | `SAR → OPT` | 0.09% | 0.51% | 0.74% | 3.48% | 0.0038 | 0.583 / 0.697 |
| 2A: Frozen-space MLP adapter | `SAR → OPT` | 0.54% | 2.44% | 3.93% | 11.88% | 0.0171 | 0.255 / 0.395 |
| 2B: ConvNeXt-Tiny → frozen CLIP | `SAR → OPT` | 1.61% | 4.05% | 5.78% | 16.50% | 0.0316 | 0.234 / 0.333 |
| **2C: Symmetric Dual ConvNeXt-Tiny** (epoch 16) | `SAR → OPT` | **2.14%** | **6.94%** | **11.35%** | **25.49%** | **0.0505** | 0.853 / 0.916 |
| **2C: Symmetric Dual ConvNeXt-Tiny** (epoch 16) | `OPT → SAR` | **2.17%** | **6.67%** | **10.51%** | **25.49%** | **0.0490** | 0.853 / 0.917 |

Versus zero-shot RemoteCLIP: **~24× R@1 · ~15× R@10 · ~13× MRR@50**. Epoch-wise telemetry is in `data/benchmark_step2c.json`.

### Reading the numbers

- **Multipliers are relative to a near-random baseline.** The absolute R@1 is ~2%; R@50 is ~25%. Treat ASE-02 as a candidate-retrieval and exploration tool, not a precise geo-localization oracle.
- **Similarity values are not comparable across rows.** Each stage lives in a different embedding space, so `0.853` in Step 2C is not "better" than `0.583` in the zero-shot row.
- **R@k is exact-pair.** A visually correct neighbouring patch from the same scene counts as a miss, so the metric is strict by construction.

### Training recipe (Step 2C)

| Component | Setting |
|---|---|
| **Backbone** | `convnext_tiny.fb_in22k_ft_in1k`, independent SAR and Optical branches · stochastic depth `0.2` · gradient checkpointing · 512-D L2-normalized projection heads |
| **Objective** | Symmetric InfoNCE with learnable CLIP-style logit temperature |
| **Augmentation** | Synchronized D4 dihedral transforms (flips, 90° rotations, identical-coordinate `RandomResizedCrop` 0.75–1.0) + independent SAR multiplicative speckle/brightness jitter and Optical color jitter |
| **Optimization** | AdamW (`backbone_lr=1e-4`, `head_lr=1e-3`, `weight_decay=2e-2`) · cosine decay, 2-epoch warmup · FP16 AMP on a Tesla T4 |

`training/` covers Step 2C structural model training and structural index export (`struct_sar_vectors.npy`, `struct_opt_vectors.npy`, `struct_keys.npy`):

```bash
pip install -r training/requirements-train.txt
python training/train_dual_convnext.py --data-dir dataset/gallery --output-dir outputs/ase_v2_dual
python training/export_structural_index.py --data-dir dataset/gallery --checkpoint models/dual_convnext_best.pt --output-dir data
```

---

## Performance, Security & Quality

### Performance

| Metric | Before | After | Delta |
|---|---:|---:|---:|
| Loaded engine RSS | 1689.6 MB | 1590.9 MB | **−98.7 MB** |
| Cold engine boot | 6.11 s | 2.29 s | **2.67× faster** |
| 1-click sample search (`live_encode=false`) | 213.10 ms | 3.68 ms | **57.9× faster** |
| Docker image size | 2.15 GB | 1.25 GB | **−900 MB** (`COPY --chown` + single-layer `git` purge) |

| Operation (CPU) | Latency |
|---|---:|
| Exact FAISS inner-product search (15,999 vectors) | 3–12 ms |
| Live cached `SAR → OPT` on Azure Container Apps | ~10 ms |
| Live `Text → OPT` (RemoteCLIP encode + search) | ~45–150 ms (~79 ms on Azure 2 vCPU) |
| Live image upload encode + search | ~75–180 ms |

### Security & reliability

- **Safe deserialization and pinned deps.** Checkpoints load with `torch.load(..., weights_only=True)`. RemoteCLIP is constructed via `clip.model.build_model(state_dict)` with zero runtime downloads, and `openai/CLIP` is pinned to a specific commit SHA in `requirements.txt`.
- **Upload and memory protection.** Streaming 5 MB cap (`413 Payload Too Large`), Pillow decompression-bomb guard (`Image.MAX_IMAGE_PIXELS = 16_000_000`, max `4096×4096`), threadpool image decoding with context managers.
- **Proxy-aware abuse control.** `asyncio.Semaphore(2)` around inference; `slowapi` limits (`60/min` general, `30/min` search) keyed via `X-Forwarded-For` behind reverse proxies (`--proxy-headers --forwarded-allow-ips=*`).
- **Transport and container hardening.** Strict CORS (`allow_credentials=False`, `GET`/`POST` only), security-headers middleware (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`), non-root container user (`uid 10001`), and generic `503`/`404` responses without leaking internal paths.

### Verification

| Check | Command | Result |
|---|---|---|
| Tests | `pytest backend/tests -v` | **21/21 passed** (routes, upload guards, path traversal, filtered `IDSelectorArray` `gt_rank` parity, proxy IP limiter, `GALLERY_BASE_URL` override) |
| Security lint | `bandit -r backend/app -ll` | **0 Medium/High** |
| Lint | `ruff check backend/ scripts/` | **0 errors** |
| Dependency audit | `pip-audit -r backend/requirements.txt` | **0 known vulnerabilities** |
| Frontend build | `npm run build` (in `frontend/`) | **0 TypeScript / Vite errors** |

---

## Deployment

Production splits compute, static assets, and UI across three tiers so the ML container stays small and idle compute costs stay zero:

| Layer | Host | Configuration |
|---|---|---|
| **Frontend SPA** | Vercel (`frontend/`) | Vite static build + `vercel.json` SPA rewrites; `VITE_API_BASE_URL` points to the backend HTTPS endpoint |
| **Inference API** | Azure Container Apps (`centralindia`) | `ghcr.io/tusharsingh-sde/ase-backend:v1` · `2.0 vCPU` · `4.0 GiB RAM` · `min-replicas 0` / `max-replicas 1` |
| **Image Gallery** | Azure Blob Storage (`Standard_LRS`) | 31,998 PNGs (3.03 GB) served over public HTTPS with `Cache-Control: public, max-age=31536000, immutable` |

### Container build

The root `Dockerfile` installs CPU-only PyTorch wheels (`--index-url https://download.pytorch.org/whl/cpu`), purges `git` in the same layer, uses `COPY --chown=appuser:appuser` to avoid overlayfs duplication on `models/` (`797 MB`) and `data/` (`101 MB`), and excludes `dataset/gallery/` via `.dockerignore`.

```bash
docker build -t ase-backend:local .

docker run --rm -p 8000:8000 \
  -e GALLERY_BASE_URL="https://<your-object-storage-url>/gallery" \
  -e ALLOWED_ORIGINS="http://localhost:5173" \
  ase-backend:local
```

---

## Quick Start

### Prerequisites

- Python `3.10`–`3.12` (verified on `3.12.10`)
- Node.js `18+` and npm
- ~4.0 GB disk for checkpoints (`0.78 GB`), `.npy` indexes (`0.10 GB`), and the full image gallery (`3.03 GB`)

### 1. Clone and install the backend

```bash
git clone https://github.com/tusharsingh-sde/ASE-Antrikhsa-Search-Engine.git
cd ASE-Antrikhsa-Search-Engine

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

### 2. Add weights, indexes and gallery

Large binaries are excluded from Git.

| Asset | Source | Destination |
|---|---|---|
| RemoteCLIP weights | `RemoteCLIP-ViT-B-32.pt` from [ChenDelong1999/RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) | `models/RemoteCLIP-ViT-B-32.pt` |
| Structural checkpoint | `dual_convnext_best.pt` | `models/` |
| Metadata and vector indexes | `metadata.json`, `semantic_opt_*.npy`, `struct_*.npy` | `data/` |
| Image gallery | [SEN12MS paired gallery archive](https://drive.google.com/file/d/1nrXonG05ZwLpaSLzCyCR_o5QKN6jChov/view?usp=sharing) (extract PNGs) | `dataset/gallery/` |

### 3. Run the backend and verify

```bash
# API on :8000
uvicorn app.main:app --app-dir backend --reload --port 8000

# In another shell, from the repo root
pytest backend/tests -v
ruff check backend/ scripts/
bandit -r backend/app -ll
python scripts/smoke_test.py
```

### 4. Run the frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api` and `/gallery` to `http://127.0.0.1:8000`.

---

## API Reference

Interactive OpenAPI docs are served at `GET /docs`.

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | Runtime device, engine readiness flags, gallery mount status |
| `GET` | `/api/stats` | Corpus counts, ROI/season/split distributions, Step 2C metrics |
| `GET` | `/api/samples` | Random paired SAR–Optical patches (`split=val\|train\|all`, `season`, `count`) |
| `POST` | `/api/search/text` | Natural-language search over Optical imagery (RemoteCLIP) with filters |
| `POST` | `/api/search/image` | Upload a SAR or Optical image (≤ 5 MB) for `cross_modal` or `same_modal` retrieval |
| `POST` | `/api/search/sample` | Cached (< 5 ms local) retrieval by `pair_key` with exact `ground_truth_rank` (`live_encode=true` optional) |
| `GET` | `/gallery/{filename}` | Local static PNG serving when `GALLERY_BASE_URL=/gallery` |

### Examples

```bash
# Text -> Optical semantic search (unseen validation split)
curl -X POST http://127.0.0.1:8000/api/search/text \
  -H "Content-Type: application/json" \
  -d '{
    "query": "river winding through dense forest",
    "top_k": 6,
    "split": "val"
  }'

# 1-click cached cross-modal sample search (SAR -> Optical)
curl -X POST "http://127.0.0.1:8000/api/search/sample?pair_key=ROIs1970_fall_s1_72_p68&query_modality=SAR&retrieval_mode=cross_modal&top_k=6"
```

---

## Configuration

### Backend (`backend/app/config.py`)

| Variable | Default | Description |
|---|---|---|
| `ASE_ROOT_DIR` | repository root | Base directory for resolving `data/`, `models/` and `dataset/` |
| `DATA_DIR` | `<root>/data` | `metadata.json` and `.npy` vector arrays |
| `MODELS_DIR` | `<root>/models` | `.pt` model checkpoints |
| `GALLERY_DIR` | `<root>/dataset/gallery` | Local directory mounted at `/gallery` when present |
| `GALLERY_BASE_URL` | `/gallery` | Base URL prefix for image URLs; set to an object-storage container URL in production |
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173` | Comma-separated CORS allowlist (exact origins, no trailing slash) |

### Frontend (`frontend/src/lib/api.ts`)

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `""` (uses Vite proxy) | Production backend base URL (no trailing slash) |

---

## Project Structure

```text
ASE/
├── Dockerfile                      # CPU-only Python 3.12 container (non-root)
├── .dockerignore                   # Excludes gallery (3.03 GB), frontend, training, tests, caches
├── backend/
│   ├── requirements.txt            # Pinned openai/CLIP SHA + FastAPI / FAISS / PyTorch stack
│   ├── app/
│   │   ├── main.py                 # FastAPI app, lifespan, security middleware, proxy-aware rate limits
│   │   ├── config.py               # Environment-driven paths, GALLERY_BASE_URL and CORS
│   │   ├── schemas.py              # Pydantic v2 request/response schemas
│   │   └── services/
│   │       ├── encoders.py         # weights_only RemoteCLIP and Dual ConvNeXt-Tiny loaders
│   │       └── engine.py           # Single-copy FAISS IndexFlatIP and IDSelectorArray filtering
│   └── tests/
│       ├── conftest.py             # TestClient lifespan fixture
│       └── test_api.py             # 21 functional, security, proxy and filtered-rank regression tests
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts              # Dev proxy (/api, /gallery -> :8000)
│   ├── vercel.json                 # SPA history-fallback rewrites
│   ├── public/textures/            # Local Earth, cloud, normal and SEN12MS swath textures
│   └── src/
│       ├── App.tsx                 # History-synced two-screen router
│       ├── lib/api.ts              # Typed REST client (VITE_API_BASE_URL aware)
│       ├── types/api.ts            # Shared API contracts
│       └── components/
│           ├── OrbitalCanvas.tsx   # Custom GLSL Earth, clouds, satellite and radar swath
│           ├── LandingScreen.tsx   # 100dvh orbital landing
│           ├── WorkspaceScreen.tsx # Search console, filters, sample strip
│           ├── SplitSliderCard.tsx # 1:1 SAR | Optical split-slider card
│           ├── LightboxModal.tsx   # Full-resolution pair inspector
│           └── InfoDrawer.tsx      # Full-screen technical documentation
├── data/
│   ├── benchmark_step2c.json       # Locked Step 2C validation telemetry
│   ├── splits.json                 # Scene-disjoint 26-train / 4-val manifest
│   ├── metadata.json               # (git-ignored) Parsed SEN12MS pair metadata
│   ├── semantic_opt_*.npy          # (git-ignored) RemoteCLIP optical vectors and keys
│   └── struct_*.npy                # (git-ignored) Dual ConvNeXt SAR/OPT vectors and keys
├── scripts/
│   ├── eval_baseline.py            # Zero-shot L2 vs cosine retrieval evaluation
│   ├── split.py                    # Splits raw stitched 2:1 SAR|OPT patches
│   └── smoke_test.py               # 6-point live API and static gallery check
├── training/                       # Step 2C structural training & index export
│   ├── requirements-train.txt
│   ├── train_dual_convnext.py      # Symmetric Dual ConvNeXt-Tiny training + FAISS val eval
│   └── export_structural_index.py  # Exports struct_sar/opt_vectors.npy & struct_keys.npy
├── models/                         # (git-ignored) RemoteCLIP and Dual ConvNeXt checkpoints
├── dataset/gallery/                # (git-ignored) 31,998 SAR and Optical PNG patches
└── pytest.ini
```

---

## Known Limitations

- **Modest absolute accuracy.** Exact-pair R@1 is ~2% and R@50 ~25%. Strong relative gains over zero-shot, but not yet a precise matcher.
- **Small validation set.** Only 4 held-out scenes (3,358 pairs), so results carry high variance and limited geographic diversity.
- **Narrow data.** SEN12MS only, from two ROI/season groups (`ROIs1970` Fall, `ROIs1868` Summer). Generalization to other sensors, regions or seasons is untested.
- **Text search is unbenchmarked.** Text → Optical quality is inherited from RemoteCLIP; no quantitative text-retrieval benchmark is reported here yet.
- **Scale-to-zero cold starts.** Production runs with `min-replicas 0` on Azure Container Apps to keep idle cost zero; the first request after idle takes ~15–25 s to pull/boot the image and load both models into RAM.
- **CPU-only inference.** Reported latencies are CPU measurements; training was done on a single Tesla T4.

---

## Roadmap

- [x] Scene-disjoint evaluation pipeline and zero-shot RemoteCLIP modality-gap audit
- [x] Symmetric Dual ConvNeXt-Tiny training and full 31,998-image structural index export
- [x] Hardened FastAPI dual-space backend (21/21 pytest, 0 Bandit/Ruff, −98.7 MB RAM, < 5 ms cached sample search)
- [x] Two-screen React + Three.js frontend (1:1 SAR/OPT split-slider cards, lightbox, in-app docs, mobile-first)
- [x] Containerized production deployment (`Dockerfile`, proxy-aware rate limiting, Azure Blob gallery offload, Azure Container Apps + Vercel)
- [ ] ONNX Runtime / INT8 quantization for lower CPU memory footprint and faster cold starts
- [ ] Quantitative `Text → Optical` benchmark suite

---

## Acknowledgements

- [SEN12MS](https://mediatum.ub.tum.de/1474000) for the paired Sentinel-1 / Sentinel-2 dataset
- [RemoteCLIP](https://github.com/ChenDelong1999/RemoteCLIP) for the remote-sensing vision-language backbone
- [FAISS](https://github.com/facebookresearch/faiss), [timm](https://github.com/huggingface/pytorch-image-models) (ConvNeXt), [FastAPI](https://fastapi.tiangolo.com/), [Three.js](https://threejs.org/)

## License

Released under the [MIT License](LICENSE).

## Author

Built by **Tushar Singh** ([@tusharsingh-sde](https://github.com/tusharsingh-sde)).
