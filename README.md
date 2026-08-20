# Bangla Live Captions

Real-time Bengali speech-to-text over a WebSocket. One container, one process,
model baked in — no setup, no model download, no GPU required.

```bash
docker run -p 8000:8000 sayedshaun/bangla-live-cc
```

Open **http://localhost:8000/index.html** and click *Start* to caption your
microphone, or point your own client at `ws://localhost:8000/ws`.

This repository is the source for the
[`sayedshaun/bangla-live-cc`](https://hub.docker.com/r/sayedshaun/bangla-live-cc)
image.

---

## Quick start

| | |
|---|---|
| CPU | `docker run -p 8000:8000 sayedshaun/bangla-live-cc` |
| GPU | `docker run --gpus all -p 8000:8000 sayedshaun/bangla-live-cc --device cuda` |

`--device cuda` needs `nvidia-container-toolkit` on the host, nothing else —
the CUDA runtime is inside the image. Without a usable GPU it logs the reason
and runs on the CPU rather than failing to start.

The container never contacts the network at runtime: the weights are baked in,
so it starts under `--network none` with no first-request delay.

## Endpoints

| | |
|---|---|
| `WS /ws` | the service — send audio, receive captions |
| `GET /index.html` | demo page: microphone in, captions out |
| `GET /health` | `{"status":"ok"}` once the model is loaded, `"loading"` before |
| `GET /info` | model, active device, sample rate, caption cadence |

## How to talk to it

Send **binary frames of 16-bit little-endian mono PCM at 16 kHz**. Frame size
is up to you — the server buffers and cuts at its own boundaries.

Each caption comes back as a JSON text frame:

```json
{"text": "জার্মানির অনেক বেক করা খাবারগুলি", "is_final": true}
```

- `is_final: false` — **interim**. A provisional guess at the chunk being
  spoken right now, refreshed every second. Replace whatever you rendered from
  the previous interim.
- `is_final: true` — **final**. The chunk is committed; append it and start a
  fresh line. Sent every 3 seconds.

### Python client

```python
import asyncio, json, wave, websockets

async def main():
    with wave.open("audio.wav", "rb") as wf:      # 16 kHz, mono, 16-bit
        pcm = wf.readframes(wf.getnframes())
    step = 16000 * 100 // 1000 * 2                # 100 ms frames

    async with websockets.connect("ws://localhost:8000/ws") as ws:
        async def send():
            for i in range(0, len(pcm), step):
                await ws.send(pcm[i : i + step])
                await asyncio.sleep(0.1)
            await ws.close()

        async def recv():
            async for msg in ws:
                m = json.loads(msg)
                print("final  " if m["is_final"] else "interim", m["text"])

        await asyncio.gather(send(), recv())

asyncio.run(main())
```

The demo page at `/index.html` is the browser equivalent, complete and
working — open it and view source.

## Options

The image takes two flags; everything else is fixed and shipped.

| flag | default | |
|---|---|---|
| `--device cpu\|cuda` | `cpu` | where the model runs. `cuda` also needs `--gpus all` |
| `--interim SECONDS` | `1.0` | how often the in-progress caption refreshes. `0` sends final captions only, which is the cheapest |

```bash
docker run -p 8000:8000 sayedshaun/bangla-live-cc --interim 0.5
docker run --gpus all -p 8000:8000 sayedshaun/bangla-live-cc --device cuda --interim 0
```

Captions finalize every 3 seconds, audio is 16 kHz mono, and the model is the
one baked in. Those are properties of the image rather than knobs — `GET
/info` reports whatever the running container is actually using.

Everything else lives in `src/core/config.py` and is deliberately not
environment-driven: change a value, rebuild, publish.

---

## Building it yourself

### Get the model

The weights are **not in this repository** — they are ~94 MB and are fetched
into `model/` at build time. `Dockerfile` expects them at `model/` in the
build context:

```bash
mkdir -p model
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09.tar.bz2 \
  | tar xj --strip-components=1 -C model
```

`model/` must end up holding `encoder.onnx`, `decoder.onnx`, `joiner.onnx`
and `tokens.txt`. `ZipformerEngine.require_model_files` checks exactly those
and names any that are missing.

### Build and run

```bash
docker build -t bangla-live-cc .
docker run -p 8000:8000 bangla-live-cc
```

### Running without Docker

Outside a container there is no `/model`, so `settings.checkpoint` falls back
to the Hugging Face repo id and downloads the weights on first start — which
is why `huggingface-hub` is an optional `hub` extra:

```bash
pip install -e ".[dev,hub]"
python main.py
```

## Layout

```
main.py              entrypoint — parses --device/--interim, then serves
src/core/config.py   every fixed setting; PROVIDER is the one thing startup rewrites
src/core/logging.py  loguru sinks, stderr + daily rotating file
src/livecc/app.py    FastAPI app: /health, /info, /ws, and the demo page
src/livecc/engine.py sherpa-onnx Zipformer wrapper, CUDA preload and CPU fallback
src/livecc/session.py the chunking loop — interim vs final, independent of the model
src/utils/itn.py     Bengali spelled-out numerals → digits
static/index.html    the demo page
```

## What's inside

A [sherpa-onnx streaming Zipformer](https://huggingface.co/csukuangfj2/sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09)
transducer (Apache-2.0 upstream), loaded directly into the process that owns
the WebSocket — no separate model server, no HTTP hop, no audio decoding. It
runs on onnxruntime, so there is no PyTorch in the image.

Model output is post-processed by `src/utils/itn.py`, which rewrites
spelled-out Bengali numbers as digits ("আটশো দুই" → "802"). The checkpoint
always spells numbers out while real transcripts use digits; on this project's
FLEURS benchmark that formatting gap accounted for 38% of all word errors.
The conversion is an allowlist, so an unrecognised numeral is left untouched
rather than mangled.

## Known limits

- Chunks are cut at **fixed time offsets**, so a word straddling a boundary
  can be clipped (`হ্যাজনেল` instead of `হ্যাজনেলট`). The cut cannot wait for
  a pause it has not heard yet.
- Interim captions **re-transcribe the whole in-progress chunk** rather than
  decoding incrementally.
- Bengali only.

## Tags

| tag | |
|---|---|
| `latest`, `0.2.0` | current — CPU and CUDA in one image, ~2.2 GB download |
| `0.1.0` | superseded; configured by environment variables instead of flags |
