import asyncio
import io
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.config import settings
from app.schemas import (
    HealthResponse,
    SamplesResponse,
    SearchResponse,
    StatsResponse,
    TextSearchRequest,
)
from app.services.engine import engine

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024
MAX_IMAGE_DIM = 4096
Image.MAX_IMAGE_PIXELS = 16_000_000

INFERENCE_SEMAPHORE = asyncio.Semaphore(2)


def _client_ip(request: Request) -> str:
    """Resolve real client IP behind reverse proxies (Azure Container Apps / Envoy)."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        client_ip = forwarded.split(",")[0].strip()
        if client_ip:
            return client_ip
    return get_remote_address(request)


limiter = Limiter(key_func=_client_ip)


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

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


if settings.GALLERY_DIR.exists():
    app.mount("/gallery", StaticFiles(directory=str(settings.GALLERY_DIR)), name="gallery")


async def _read_upload_bounded(
    file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES
) -> bytes:
    chunks: list[bytes] = []
    total = 0
    try:
        while chunk := await file.read(UPLOAD_CHUNK_BYTES):
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(
                    status_code=413, detail="Uploaded image exceeds 5 MB limit."
                )
            chunks.append(chunk)
    finally:
        await file.close()
    if total == 0:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    return b"".join(chunks)


def _decode_image_safe(raw_bytes: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.width > MAX_IMAGE_DIM or img.height > MAX_IMAGE_DIM:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image dimensions exceed {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM} limit.",
                )
            return img.convert("RGB")
    except HTTPException:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.")


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
@limiter.limit("60/minute")
def health(request: Request):
    return HealthResponse(
        status="ok",
        device=str(engine.device),
        semantic_engine_ready=engine.semantic_ready,
        structural_engine_ready=engine.structural_ready,
        gallery_mounted=settings.GALLERY_DIR.exists(),
    )


@app.get("/api/stats", response_model=StatsResponse, tags=["System"])
@limiter.limit("60/minute")
def stats(request: Request):
    m = engine.metadata
    if not m:
        raise HTTPException(status_code=503, detail="Service metadata unavailable.")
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
@limiter.limit("60/minute")
def get_samples(
    request: Request,
    split: Literal["val", "train", "all"] = Query(default="val"),
    count: int = Query(default=8, ge=1, le=24),
    season: Literal["summer", "fall"] | None = Query(default=None),
):
    samples = engine.get_samples(split=split, count=count, season=season)
    return SamplesResponse(split=split, count=len(samples), samples=samples)


@app.post("/api/search/text", response_model=SearchResponse, tags=["Search"])
@limiter.limit("30/minute")
async def search_by_text(request: Request, payload: TextSearchRequest):
    try:
        async with INFERENCE_SEMAPHORE:
            return await run_in_threadpool(
                engine.search_text,
                payload.query,
                payload.top_k,
                payload.season,
                payload.roi,
                payload.split,
            )
    except RuntimeError:
        raise HTTPException(status_code=503, detail="Semantic search engine is unavailable.")


@app.post("/api/search/image", response_model=SearchResponse, tags=["Search"])
@limiter.limit("30/minute")
async def search_by_image(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    query_modality: Literal["auto", "SAR", "OPT"] = Form(default="auto"),
    retrieval_mode: Literal["cross_modal", "same_modal"] = Form(default="cross_modal"),
    top_k: int = Form(default=6, ge=1, le=24),
    season: Literal["summer", "fall"] | None = Form(default=None),
    roi: str | None = Form(default=None),
    split: Literal["train", "val"] | None = Form(default=None),
):
    raw_bytes = await _read_upload_bounded(file)
    image = await run_in_threadpool(_decode_image_safe, raw_bytes)

    try:
        async with INFERENCE_SEMAPHORE:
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
    except LookupError:
        raise HTTPException(
            status_code=503, detail="Structural cross-modal engine is unavailable."
        )


@app.post("/api/search/sample", response_model=SearchResponse, tags=["Search"])
@limiter.limit("30/minute")
async def search_by_sample(
    request: Request,
    pair_key: str = Query(...),
    query_modality: Literal["SAR", "OPT"] = Query(default="SAR"),
    retrieval_mode: Literal["cross_modal", "same_modal"] = Query(default="cross_modal"),
    top_k: int = Query(default=6, ge=1, le=24),
    season: Literal["summer", "fall"] | None = Query(default=None),
    roi: str | None = Query(default=None),
    split: Literal["train", "val"] | None = Query(default=None),
    live_encode: bool = Query(default=False),
):
    """1-click demo search using an indexed sample (cached vector by default)."""
    async def _run_sample() -> SearchResponse:
        return await run_in_threadpool(
            engine.search_sample,
            pair_key,
            query_modality,
            retrieval_mode,
            top_k,
            season,
            roi,
            split,
            live_encode,
        )

    try:
        if live_encode:
            async with INFERENCE_SEMAPHORE:
                return await _run_sample()
        return await _run_sample()
    except KeyError:
        raise HTTPException(status_code=404, detail="Sample pair not found.")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Requested sample image is unavailable.")
    except LookupError:
        raise HTTPException(
            status_code=503, detail="Structural cross-modal engine is unavailable."
        )
