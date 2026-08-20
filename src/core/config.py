"""Fixed runtime configuration.

Deliberately not environment-driven: the published image exposes `--device`
and nothing else, so these values are the publisher's to set here and ship,
not the operator's to tune per container. Change one, rebuild, publish.
"""

from pathlib import Path

DEFAULT_MODEL = "csukuangfj2/sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09"

BAKED_MODEL_DIR = Path("/model")


class Settings:
    """Service constants. PROVIDER is the one field startup rewrites, from
    --device."""

    PROVIDER = "cpu"

    ZIPFORMER_NUM_THREADS = 2
    ZIPFORMER_DECODING_METHOD = "greedy_search"
    ZIPFORMER_MAX_ACTIVE_PATHS = 4

    SAMPLE_RATE = 16000

    ITN_ENABLED = True
    ITN_MIN_VALUE = 10

    PORT = 8000

    LIVE_CC_CHUNK_SECONDS = 3.0
    LIVE_CC_INTERIM_INTERVAL_SECONDS = 1.0
    LIVE_CC_INPUT_SAMPLE_RATE = 16000

    LOG_LEVEL = "INFO"
    LOG_DIR = ".logs"

    @property
    def checkpoint(self) -> str:
        """The weights baked into the image, or the Hugging Face repo they
        came from when running outside it."""
        if BAKED_MODEL_DIR.is_dir():
            return str(BAKED_MODEL_DIR)
        return DEFAULT_MODEL


settings = Settings()
