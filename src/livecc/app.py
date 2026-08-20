"""Live captions over a WebSocket, with the model in this process."""

import asyncio
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles

from src.core.config import settings
from src.livecc.engine import ZipformerEngine
from src.livecc.session import run_live_cc_session
from src.utils.itn import bengali_numerals_to_digits

INT16_FULL_SCALE = 32768.0

STATIC_DIR = "static"

engine: ZipformerEngine | None = None


def pcm_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert 16-bit little-endian PCM to float32 in [-1, 1].

    Scales by 2**15 rather than 2**15-1 so -32768 lands exactly on -1.0.
    """
    return np.frombuffer(pcm_bytes, dtype="<i2").astype(np.float32) / INT16_FULL_SCALE


def transcribe_chunk(pcm_bytes: bytes, sample_rate: int) -> str:
    """Transcribe one chunk. Blocking, so callers run it on a worker thread."""
    audio = pcm_to_float32(pcm_bytes)
    if audio.size == 0:
        return ""
    texts = engine.transcribe([audio], sample_rate=sample_rate)
    text = texts[0] if texts else ""
    if settings.ITN_ENABLED:
        text = bengali_numerals_to_digits(text, min_value=settings.ITN_MIN_VALUE)
    return text


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model before the port accepts, so healthy means able to caption."""
    global engine
    engine = ZipformerEngine(
        model=settings.checkpoint,
        provider=settings.PROVIDER,
        num_threads=settings.ZIPFORMER_NUM_THREADS,
        decoding_method=settings.ZIPFORMER_DECODING_METHOD,
        max_active_paths=settings.ZIPFORMER_MAX_ACTIVE_PATHS,
        sample_rate=settings.SAMPLE_RATE,
    )
    engine.load()
    yield


def create_livecc_app() -> FastAPI:
    """Build the app: health, info, the caption socket, and the demo page."""
    app = FastAPI(
        title="Bangla live captions",
        docs_url=None,
        redoc_url=None,
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok" if engine is not None else "loading"}

    @app.get("/info")
    def info() -> dict:
        """Report the provider that loaded, which a cuda request may have
        downgraded to cpu."""
        return {
            "service": "live-cc",
            "model": settings.checkpoint,
            "provider": engine.provider if engine else settings.PROVIDER,
            "language": "bn",
            "input_sample_rate": settings.LIVE_CC_INPUT_SAMPLE_RATE,
            "chunk_seconds": settings.LIVE_CC_CHUNK_SECONDS,
            "interim_interval_seconds": settings.LIVE_CC_INTERIM_INTERVAL_SECONDS,
        }

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        """Raw 16-bit mono PCM in at LIVE_CC_INPUT_SAMPLE_RATE, one JSON
        caption out per chunk: {"text": str, "is_final": bool}."""
        await websocket.accept()

        async def transcribe(pcm_bytes: bytes, sample_rate: int) -> str:
            """Decode off the event loop; a chunk is tens of ms of CPU and
            would stall every other connection's socket reads."""
            return await asyncio.to_thread(transcribe_chunk, pcm_bytes, sample_rate)

        await run_live_cc_session(
            websocket,
            transcribe,
            input_sample_rate=settings.LIVE_CC_INPUT_SAMPLE_RATE,
            chunk_seconds=settings.LIVE_CC_CHUNK_SECONDS,
            interim_interval_seconds=settings.LIVE_CC_INTERIM_INTERVAL_SECONDS,
        )

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")

    return app


app = create_livecc_app()
