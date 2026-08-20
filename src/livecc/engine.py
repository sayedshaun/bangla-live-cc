from pathlib import Path

import numpy as np
from loguru import logger

MODEL_FILES = ("encoder.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")

TAIL_PADDING_SECONDS = 0.4

CUDA_LIBRARIES = (
    "libcudart.so.12",
    "libnvJitLink.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcufft.so.11",
    "libcurand.so.10",
    "libcudnn.so.9",
)


class ZipformerEngine:
    """A sherpa-onnx streaming Zipformer transducer.

    Two entry points onto one recognizer: transcribe() for complete
    utterances, and create_stream()/accept_waveform()/result() for audio that
    arrives over time and can be decoded incrementally.
    """

    def __init__(
        self,
        model: str,
        provider: str = "cpu",
        device_index: int = 0,
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
        max_active_paths: int = 4,
        sample_rate: int = 16000,
        enable_endpoint_detection: bool = False,
    ):
        self.model = model
        self.provider = provider
        self.device_index = device_index
        self.num_threads = num_threads
        self.decoding_method = decoding_method
        self.max_active_paths = max_active_paths
        self.sample_rate = sample_rate
        self.enable_endpoint_detection = enable_endpoint_detection
        self.recognizer = None

    def load(self, warmup_seconds: float = 1.0) -> None:
        """Resolve the model files, build the recognizer, run a warmup decode.

        A cuda request that cannot be satisfied falls back to cpu and updates
        `provider`, so one image serves a GPU host and a laptop. Warmup is
        best-effort: it only pays onnxruntime's init cost up front.
        """
        model_dir = self.resolve_model_dir(self.model)

        if self.provider == "cuda":
            self.preload_cuda_libraries()
            try:
                self.recognizer = self.build_recognizer(model_dir, "cuda")
            except Exception as exc:
                logger.warning(
                    f"CUDA provider unavailable ({exc}); falling back to CPU. "
                    f"A GPU needs the CUDA build of sherpa-onnx, an NVIDIA "
                    f"runtime in the container, and a visible device."
                )
                self.provider = "cpu"

        if self.recognizer is None:
            self.recognizer = self.build_recognizer(model_dir, self.provider)

        if warmup_seconds > 0:
            try:
                silence = np.zeros(
                    int(self.sample_rate * warmup_seconds), dtype=np.float32
                )
                self.transcribe([silence], sample_rate=self.sample_rate)
                logger.info("Zipformer model warmed up")
            except Exception as exc:
                logger.warning(
                    f"Zipformer model warmup failed (continuing anyway): {exc}"
                )

        logger.info("Zipformer model loaded")

    def build_recognizer(self, model_dir: Path, provider: str):
        """Construct the recognizer on `provider`. Raises if it can't."""
        import sherpa_onnx

        placement = f"cuda:{self.device_index}" if provider == "cuda" else provider
        logger.info(
            f"Loading sherpa-onnx streaming Zipformer from '{model_dir}' "
            f"({placement}, threads={self.num_threads})"
        )
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=str(model_dir / "encoder.onnx"),
            decoder=str(model_dir / "decoder.onnx"),
            joiner=str(model_dir / "joiner.onnx"),
            tokens=str(model_dir / "tokens.txt"),
            num_threads=self.num_threads,
            sample_rate=self.sample_rate,
            decoding_method=self.decoding_method,
            max_active_paths=self.max_active_paths,
            enable_endpoint_detection=self.enable_endpoint_detection,
            provider=provider,
            device=self.device_index,
        )

    def transcribe(
        self,
        audios: list[np.ndarray],
        batch_size: int = 4,
        sample_rate: int = 16000,
    ) -> list[str]:
        """Transcribe complete utterances, decoding them as one batch."""
        if self.recognizer is None:
            raise RuntimeError(
                "ZipformerEngine.load() must be called before transcribe()"
            )
        if not audios:
            return []

        streams = []
        for audio in audios:
            stream = self.create_stream()
            self.accept_waveform(stream, audio, sample_rate)
            self.finish(stream, sample_rate)
            streams.append(stream)

        self.drain(streams)
        return [self.result(s) for s in streams]

    def create_stream(self):
        if self.recognizer is None:
            raise RuntimeError(
                "ZipformerEngine.load() must be called before create_stream()"
            )
        return self.recognizer.create_stream()

    def accept_waveform(
        self, stream, audio: np.ndarray, sample_rate: int | None = None
    ) -> None:
        """Feed samples to `stream`. Does not decode — call drain()."""
        stream.accept_waveform(
            sample_rate or self.sample_rate,
            np.ascontiguousarray(audio, dtype=np.float32),
        )

    def finish(self, stream, sample_rate: int | None = None) -> None:
        """Mark the utterance complete, flushing the encoder's right-context.

        TAIL_PADDING_SECONDS of silence goes in before input_finished(), or
        the final word is truncated. `sample_rate` must match what
        accept_waveform was given: sherpa-onnx builds one resampler per
        stream, so a different rate resamples the tail wrong.
        """
        rate = sample_rate or self.sample_rate
        stream.accept_waveform(
            rate, np.zeros(int(rate * TAIL_PADDING_SECONDS), dtype=np.float32)
        )
        stream.input_finished()

    def drain(self, streams: list) -> None:
        """Decode every stream until none has a full chunk left.

        decode_streams runs the encoder once over all ready streams, so
        draining together is materially cheaper than one call per stream.
        """
        while True:
            ready = [s for s in streams if self.recognizer.is_ready(s)]
            if not ready:
                return
            self.recognizer.decode_streams(ready)

    def result(self, stream) -> str:
        return self.recognizer.get_result(stream).strip()

    def is_endpoint(self, stream) -> bool:
        """True at an utterance boundary; needs enable_endpoint_detection."""
        return self.recognizer.is_endpoint(stream)

    def reset(self, stream) -> None:
        """Start a fresh utterance, keeping audio already buffered."""
        self.recognizer.reset(stream)

    @staticmethod
    def resolve_model_dir(model: str) -> Path:
        """Return a local directory holding the four model files.

        `model` is a directory (what the image points at) or a Hugging Face
        repo id. Both are checked for completeness so a checkpoint of the
        wrong kind names the setting at fault rather than a missing file.
        """
        local = Path(model).expanduser()
        if local.is_dir():
            return ZipformerEngine.require_model_files(local, model)

        from huggingface_hub import snapshot_download

        downloaded = Path(snapshot_download(model, allow_patterns=list(MODEL_FILES)))
        return ZipformerEngine.require_model_files(downloaded, model)

    @staticmethod
    def require_model_files(model_dir: Path, model: str) -> Path:
        missing = [f for f in MODEL_FILES if not (model_dir / f).is_file()]
        if missing:
            raise FileNotFoundError(
                f"MODEL_NAME='{model}' is not a sherpa-onnx zipformer model: "
                f"{model_dir} is missing {', '.join(missing)}. The zipformer "
                f"engine needs {', '.join(MODEL_FILES)} — set MODEL_NAME to a "
                f"repo or directory holding them, or leave it empty for the "
                f"default."
            )
        return model_dir

    @staticmethod
    def preload_cuda_libraries() -> list[str]:
        """dlopen the CUDA libraries from the nvidia-*-cu12 wheels.

        The CUDA provider links them by soname, but pip puts them in
        site-packages/nvidia/*/lib, which is off the loader's search path.
        Opening them RTLD_GLOBAL first avoids needing LD_LIBRARY_PATH.
        Best-effort: a genuinely missing library is sherpa-onnx's to report.
        """
        import ctypes
        import sysconfig

        lib_dirs = sorted(Path(sysconfig.get_paths()["purelib"]).glob("nvidia/*/lib"))
        loaded = []
        for soname in CUDA_LIBRARIES:
            for lib_dir in lib_dirs:
                candidate = lib_dir / soname
                if not candidate.is_file():
                    continue
                try:
                    ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
                    loaded.append(soname)
                except OSError as exc:
                    logger.debug(f"Could not preload {candidate}: {exc}")
                break
        if loaded:
            logger.info(f"Preloaded CUDA libraries: {', '.join(loaded)}")
        return loaded

