import io
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.config import settings
from app.schemas import (
    HealthResponse,
    SamplesResponse,
    SearchResponse,
    StatsResponse,
    TextSearchRequest,
)
from app.services.engine import engine


@asynccontextmanager
async def lifespan(_: FastAPI):
    engine.load()
    yield


app = FastAPI(
    title="Antriksha Search Engine (ASE) API",
    description="Dual-Space Cross-Modal Satellite Retrieval: RemoteCLIP (Semantic) + Dual ConvNeXt-Tiny (SAR <-> Optical)",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if settings.GALLERY_DIR.exists():
    app.mount("/gallery", StaticFiles(directory=str(settings.GALLERY_DIR)), name="gallery")


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
def health():
    return HealthResponse(
        status="ok",
        device=str(engine.device),
        semantic_engine_ready=engine.semantic_ready,
        structural_engine_ready=engine.structural_ready,
        gallery_mounted=settings.GALLERY_DIR.exists(),
    )


@app.get("/api/stats", response_model=StatsResponse, tags=["System"])
def stats():
    m = engine.metadata
    return StatsResponse(
        total_pairs=m["total_pairs"],
        total_images=m["total_images"],
        embed_dim=m["embed_dim"],
        seasons=m["seasons"],
        rois=m["rois"],
        splits=m["splits"],
        val_scenes=m["val_scenes"],
        semantic_engine_ready=engine.semantic_ready,
        structural_engine_ready=engine.structural_ready,
        benchmarks=engine.dual_convnext.best_metrics if engine.dual_convnext else None,
    )


@app.get("/api/samples", response_model=SamplesResponse, tags=["Discovery"])
def get_samples(
    split: Literal["val", "train", "all"] = Query(default="val"),
    count: int = Query(default=8, ge=1, le=24),
    season: Optional[Literal["summer", "fall"]] = Query(default=None),
):
    samples = engine.get_samples(split=split, count=count, season=season)
    return SamplesResponse(split=split, count=len(samples), samples=samples)


@app.post("/api/search/text", response_model=SearchResponse, tags=["Search"])
async def search_by_text(payload: TextSearchRequest):
    try:
        return await run_in_threadpool(
            engine.search_text,
            payload.query,
            payload.top_k,
            payload.season,
            payload.roi,
            payload.split,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/search/image", response_model=SearchResponse, tags=["Search"])
async def search_by_image(
    file: UploadFile = File(...),
    query_modality: Literal["auto", "SAR", "OPT"] = Form(default="auto"),
    retrieval_mode: Literal["cross_modal", "same_modal"] = Form(default="cross_modal"),
    top_k: int = Form(default=6, ge=1, le=24),
    season: Optional[Literal["summer", "fall"]] = Form(default=None),
    roi: Optional[str] = Form(default=None),
    split: Optional[Literal["train", "val"]] = Form(default=None),
):
    raw_bytes = await file.read()
    try:
        image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    try:
        return await run_in_threadpool(
            engine.search_image,
            image,
            file.filename or "query.png",
            query_modality,
            retrieval_mode,
            top_k,
            season,
            roi,
            split,
        )
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/search/sample", response_model=SearchResponse, tags=["Search"])
async def search_by_sample(
    pair_key: str = Query(...),
    query_modality: Literal["SAR", "OPT"] = Query(default="SAR"),
    retrieval_mode: Literal["cross_modal", "same_modal"] = Query(default="cross_modal"),
    top_k: int = Query(default=6, ge=1, le=24),
    season: Optional[Literal["summer", "fall"]] = Query(default=None),
    roi: Optional[str] = Query(default=None),
    split: Optional[Literal["train", "val"]] = Query(default=None),
):
    """1-click demo search directly from an indexed gallery sample (no re-upload needed)."""
    if pair_key not in engine.pairs:
        raise HTTPException(status_code=404, detail=f"Unknown pair_key: {pair_key}")

    meta = engine.pairs[pair_key]
    fname = meta["sar_file"] if query_modality == "SAR" else meta["opt_file"]
    img_path = settings.GALLERY_DIR / fname
    if not img_path.exists():
        raise HTTPException(status_code=404, detail=f"Image file missing: {fname}")

    image = Image.open(img_path).convert("RGB")
    try:
        return await run_in_threadpool(
            engine.search_image,
            image,
            fname,
            query_modality,
            retrieval_mode,
            top_k,
            season,
            roi,
            split,
        )
    except LookupError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
