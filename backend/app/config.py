import os
from pathlib import Path
from typing import ClassVar


class Settings:
    PROJECT_ROOT: Path = Path(
        os.getenv("ASE_ROOT_DIR", Path(__file__).resolve().parents[2])
    )
    DATA_DIR: Path = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
    MODELS_DIR: Path = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
    GALLERY_DIR: Path = Path(
        os.getenv("GALLERY_DIR", PROJECT_ROOT / "dataset" / "gallery")
    )
    GALLERY_BASE_URL: str = (
        os.getenv("GALLERY_BASE_URL", "/gallery").strip().rstrip("/") or "/gallery"
    )

    REMOTECLIP_WEIGHTS: Path = MODELS_DIR / "RemoteCLIP-ViT-B-32.pt"
    DUAL_CONVNEXT_WEIGHTS: Path = MODELS_DIR / "dual_convnext_best.pt"

    METADATA_PATH: Path = DATA_DIR / "metadata.json"
    SEMANTIC_OPT_VECS: Path = DATA_DIR / "semantic_opt_vectors.npy"
    SEMANTIC_OPT_KEYS: Path = DATA_DIR / "semantic_opt_keys.npy"

    STRUCT_SAR_VECS: Path = DATA_DIR / "struct_sar_vectors.npy"
    STRUCT_OPT_VECS: Path = DATA_DIR / "struct_opt_vectors.npy"
    STRUCT_KEYS: Path = DATA_DIR / "struct_keys.npy"

    ALLOWED_ORIGINS: ClassVar[list[str]] = [
        o.strip()
        for o in os.getenv(
            "ALLOWED_ORIGINS",
            "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173",
        ).split(",")
        if o.strip()
    ]


settings = Settings()
