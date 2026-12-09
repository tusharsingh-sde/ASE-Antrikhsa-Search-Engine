FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    ASE_ROOT_DIR=/app \
    GALLERY_BASE_URL=/gallery

WORKDIR /app

# libgomp1 required by faiss-cpu & torch OpenMP; git required for openai/CLIP install
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first so requirements.txt does not pull ~2.5 GB CUDA wheels
COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/backend/requirements.txt \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

# Gallery tiles (3.03 GB) are excluded via .dockerignore and served from object storage
COPY backend/app /app/backend/app
COPY data /app/data
COPY models /app/models

# Non-root runtime user
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
