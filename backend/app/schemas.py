from typing import Annotated, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints


class HealthResponse(BaseModel):
    status: str
    device: str
    semantic_engine_ready: bool
    structural_engine_ready: bool
    gallery_mounted: bool


class StatsResponse(BaseModel):
    total_pairs: int
    total_images: int
    embed_dim: int
    seasons: dict[str, int]
    rois: dict[str, int]
    splits: dict[str, int]
    val_scenes: list[str]
    semantic_engine_ready: bool
    structural_engine_ready: bool
    benchmarks: Optional[dict] = None


class TextSearchRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=2, max_length=300)]
    top_k: int = Field(default=6, ge=1, le=24)
    season: Optional[Literal["summer", "fall"]] = None
    roi: Optional[str] = None
    split: Optional[Literal["train", "val"]] = None


class SearchResultItem(BaseModel):
    rank: int
    pair_key: str
    modality: Literal["SAR", "OPT"]
    filename: str
    image_url: str
    paired_modality: Literal["SAR", "OPT"]
    paired_filename: str
    paired_image_url: str
    similarity: float
    roi: str
    season: str
    scene: str
    patch: str
    split: Literal["train", "val"]
    is_ground_truth: bool = False


class LatencyBreakdown(BaseModel):
    encode_ms: float
    search_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    engine: Literal["semantic_remoteclip", "structural_dual_convnext"]
    route: str
    query_modality: Literal["TEXT", "SAR", "OPT"]
    target_modality: Literal["SAR", "OPT"]
    total_candidates: int
    latency: LatencyBreakdown
    query_pair_key: Optional[str] = None
    ground_truth_rank: Optional[int] = None
    ground_truth_url: Optional[str] = None
    results: list[SearchResultItem]


class SamplePair(BaseModel):
    pair_key: str
    roi: str
    season: str
    scene: str
    patch: str
    split: Literal["train", "val"]
    sar_file: str
    opt_file: str
    sar_url: str
    opt_url: str


class SamplesResponse(BaseModel):
    split: str
    count: int
    samples: list[SamplePair]
