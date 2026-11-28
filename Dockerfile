# ============================================================
# EcoPulse AI - Waste Detection Production Container
# ============================================================

# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

# Prevent Python from buffering stdout/stderr and writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    MLFLOW_TRACKING_URI="sqlite:////app/mlflow.db" \
    ECOPULSE_MAX_UPLOAD_BYTES=10485760

# Install OS libraries required for OpenCV, image decoding, and healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Keep the heavyweight CPU PyTorch layer independent from application
# requirements so editing the API requirements does not reinstall PyTorch.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-api.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-api.txt

# Copy application source code, configs, checkpoints, and reports
COPY src/ ./src/
COPY scripts/start_render.sh ./scripts/start_render.sh
COPY configs/ ./configs/
COPY artifacts/checkpoints/ ./artifacts/checkpoints/
COPY reports/baseline_inference.csv reports/yolo11n_best_test_evaluation.json ./reports/

# Create a non-privileged system user for container execution
RUN useradd -m -u 1000 ecopulse && \
    chown -R ecopulse:ecopulse /app

USER ecopulse

EXPOSE 8000 10000

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl -f "http://localhost:${PORT}/health" || exit 1

# Start the EcoPulse AI FastAPI service
CMD ["sh", "scripts/start_render.sh"]

