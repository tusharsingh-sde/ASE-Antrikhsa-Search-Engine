FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    ASE_ROOT_DIR=/app \
    GALLERY_BASE_URL=/gallery

WORKDIR /app

# Create non-root user early + permanent OpenMP runtime (~1MB)
RUN useradd -m -u 10001 appuser \
    && chown appuser:appuser /app \
    && apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install git, CPU-only PyTorch + deps, and purge git in the SAME layer (zero zombie size)
COPY --chown=appuser:appuser backend/requirements.txt /app/backend/requirements.txt
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && pip install --no-cache-dir \
        torch torchvision \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/backend/requirements.txt \
    && apt-get purge -y --auto-remove git \
    && rm -rf /var/lib/apt/lists/*

# Copy app, indexes, and checkpoints directly with appuser ownership (no duplicate chown layer)
COPY --chown=appuser:appuser backend/app /app/backend/app
COPY --chown=appuser:appuser data /app/data
COPY --chown=appuser:appuser models /app/models

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--app-dir", "/app/backend", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips=*"]
