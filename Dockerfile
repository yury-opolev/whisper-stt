# Whisper STT sidecar. One CUDA runtime serving HF Transformers
# whisper-large-v3-turbo (default). Opt in to the CTranslate2 FP16 backend, same checkpoint,
# with --build-arg WHISPER_BACKEND=ctranslate2: weights are converted at build time.
# Requires NVIDIA Container Toolkit on the host (Docker Desktop on Windows handles this when WSL2 GPU passthrough is enabled).
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip \
        ffmpeg libsndfile1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv && pip install --upgrade pip

WORKDIR /app

# Exactly one backend/model per image. The revision is the verified public commit.
ARG WHISPER_BACKEND=transformers
ARG WHISPER_MODEL_REVISION=41f01f3fe87f28c78e2fbf8b568835947dd65ed9
ENV WHISPER_BACKEND=$WHISPER_BACKEND \
    WHISPER_MODEL_REVISION=$WHISPER_MODEL_REVISION

COPY requirements.txt requirements-ct2.txt ./
# torch/torchaudio from the cu124 wheel index; everything else from PyPI in one call.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
RUN if [ "$WHISPER_BACKEND" = "ctranslate2" ]; then pip install -r requirements-ct2.txt; fi

# Prefetch the weights BEFORE copying app code: it depends only on requirements +
# the prefetch script (which reads the model id from env, NOT config.py), so
# editing config/app code no longer re-triggers the multi-GB model download.
COPY scripts/ ./scripts/
RUN python scripts/prefetch_models.py

COPY *.py ./
COPY evaluation/ ./evaluation/
COPY version.json ./

EXPOSE 8000

# Long start-period: first boot loads the model before /health reports loaded.
HEALTHCHECK --interval=30s --timeout=10s --start-period=900s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        r=urllib.request.urlopen('http://localhost:8000/health'); \
        sys.exit(0 if r.status==200 else 1)" || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "5"]
