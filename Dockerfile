# The published image: model baked in, CPU and CUDA in one build.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# sherpa-onnx links ALSA even when nothing plays audio.
# Trixie renamed the package; fall back for older bases.
RUN apt-get update \
    && (apt-get install -y --no-install-recommends libasound2t64 \
        || apt-get install -y --no-install-recommends libasound2) \
    && rm -rf /var/lib/apt/lists/*

# Install the package first so dependency layers cache across source edits.
COPY pyproject.toml /build/
COPY src/ /build/src/
RUN pip install --no-cache-dir /build && rm -rf /build

# Swap in the CUDA build of sherpa-onnx and the CUDA runtime wheels, so one
# image serves a GPU host and a laptop. src/livecc/engine.py dlopens these
# and falls back to CPU when no device is usable.
RUN pip install --no-cache-dir --force-reinstall \
    "sherpa-onnx==1.13.4+cuda12.cudnn9" \
    -f https://k2-fsa.github.io/sherpa/onnx/cuda.html \
    && pip install --no-cache-dir \
    nvidia-cuda-runtime-cu12 nvidia-cublas-cu12 nvidia-cufft-cu12 \
    nvidia-curand-cu12 nvidia-cudnn-cu12 nvidia-nvjitlink-cu12

COPY main.py .
COPY static/index.html static/index.html

# The weights. Not in git — see README "Get the model".
COPY model /model

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
    CMD python -c "import urllib.request,json,sys; sys.exit(0 if json.load(urllib.request.urlopen('http://localhost:8000/health'))['status']=='ok' else 1)"

ENTRYPOINT ["python", "main.py"]
