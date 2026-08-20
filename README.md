<div align="center">

# 🎙️ Bangla Live Captions

**Real-time Bengali speech-to-text over a WebSocket.**

One container. One process. Model baked in.<br>
No setup, no model download, no GPU required.

[![Docker Pulls](https://img.shields.io/docker/pulls/sayedshaun/bangla-live-cc?logo=docker&logoColor=white&label=pulls&color=2496ED)](https://hub.docker.com/r/sayedshaun/bangla-live-cc)
[![Image Size](https://img.shields.io/docker/image-size/sayedshaun/bangla-live-cc/latest?logo=docker&logoColor=white&label=image&color=2496ED)](https://hub.docker.com/r/sayedshaun/bangla-live-cc)
[![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Runtime](https://img.shields.io/badge/runtime-onnxruntime-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![CPU · CUDA](https://img.shields.io/badge/CPU-·_CUDA-76B900?logo=nvidia&logoColor=white)](#gpu)

```bash
docker run -p 8000:8000 sayedshaun/bangla-live-cc
```

**→ open [localhost:8000/index.html](http://localhost:8000/index.html) and start talking**

</div>

---

## What you get

|  |  |
|---|---|
| ⚡ **Streaming** | Captions arrive while you speak — interim every second, committed every three |
| 📦 **Self-contained** | Weights are inside the image. Runs under `--network none` with no first-request delay |
| 🖥️ **CPU or GPU** | The same image does both. Ask for `--device cuda`; without a usable GPU it logs why and runs on CPU instead of dying |
| 🔢 **Numbers as digits** | `আটশো দুই` → `802`, so transcripts read the way Bengali is actually written |
| 🪶 **No PyTorch** | onnxruntime only — the model loads into the process that owns the socket, no model server, no HTTP hop |

---

## Quick start

<table>
<tr><th align="left">CPU</th><td>

```bash
docker run -p 8000:8000 sayedshaun/bangla-live-cc
```

</td></tr>
<tr><th align="left" id="gpu">GPU</th><td>

```bash
docker run --gpus all -p 8000:8000 sayedshaun/bangla-live-cc --device cuda
```

</td></tr>
</table>

GPU needs [`nvidia-container-toolkit`](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on the host — **nothing else**. The CUDA runtime ships inside the image.

---

## How it works

```mermaid
flowchart LR
    MIC["🎤 Browser or client"]
    subgraph C["container · one process"]
        direction TB
        WS["WebSocket /ws"]
        SESS["session.py<br/><i>buffer and cut</i>"]
        ENG["engine.py<br/><i>Zipformer</i>"]
        ITN["itn.py<br/><i>numbers → digits</i>"]
        WS --> SESS --> ENG --> ITN
    end
    MIC -- "16 kHz PCM" --> WS
    ITN -- "JSON captions" --> MIC
```

Audio is buffered and cut on **fixed time boundaries**. Every second the in-progress chunk is re-transcribed and sent as an **interim** caption; every three seconds the chunk **finalizes** and the buffer resets. Decoding runs on a worker thread, so one slow chunk never stalls another connection's socket reads.

---

## API

### Endpoints

| Method | Path | Returns |
|:--|:--|:--|
| `WS` | `/ws` | The service — audio in, captions out |
| `GET` | `/index.html` | Demo page: microphone in, captions on screen |
| `GET` | `/health` | `{"status":"ok"}` once loaded, `"loading"` before |
| `GET` | `/info` | Model, **active** device, sample rate, caption cadence |

> [!TIP]
> `/info` reports the provider that actually loaded. Ask for `cuda` on a machine without a GPU and it will honestly say `cpu`.

### Protocol

**Send** binary frames of **16-bit little-endian mono PCM at 16 kHz**. Frame size is yours to choose — the server buffers and cuts at its own boundaries.

**Receive** one JSON text frame per caption:

```json
{ "text": "জার্মানির অনেক বেক করা খাবারগুলি", "is_final": true }
```

| `is_final` | Meaning | What to do |
|:--|:--|:--|
| `false` | **Interim** — a provisional guess at the chunk being spoken now | Replace whatever you rendered from the previous interim |
| `true` | **Final** — the chunk is committed | Append it and start a fresh line |

<details>
<summary><b>Python client</b></summary>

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

</details>

<details>
<summary><b>Browser client</b></summary>

The demo page at `/index.html` is a complete, working example — open it and view source. It captures the microphone, downsamples to 16 kHz, and renders interim captions in place before committing finals.

</details>

---

## Options

The image exposes **two flags**. Everything else is fixed and shipped.

| Flag | Default | What it does |
|:--|:--|:--|
| `--device cpu\|cuda` | `cpu` | Where the model runs. `cuda` also needs `--gpus all` |
| `--interim SECONDS` | `1.0` | How often the in-progress caption refreshes. `0` sends finals only — the cheapest mode |

```bash
docker run -p 8000:8000 sayedshaun/bangla-live-cc --interim 0.5
docker run --gpus all -p 8000:8000 sayedshaun/bangla-live-cc --device cuda --interim 0
```

> [!NOTE]
> Captions finalize every 3 seconds and audio is 16 kHz mono. These are properties of the image, not knobs — they live in [`src/core/config.py`](src/core/config.py). Change one, rebuild, publish.

---

## Build it yourself

### 1 · Get the model

The weights are **not in this repository** — ~94 MB, fetched into `model/` at build time.

```bash
mkdir -p model
curl -L https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09.tar.bz2 \
  | tar xj --strip-components=1 -C model
```

`model/` must end up holding `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, and `tokens.txt`. `ZipformerEngine.require_model_files` checks for exactly those and names any that are missing.

### 2 · Build and run

```bash
docker build -t bangla-live-cc .
docker run -p 8000:8000 bangla-live-cc
```

<details>
<summary><b>Running without Docker</b></summary>

Outside a container there is no `/model`, so `settings.checkpoint` falls back to the Hugging Face repo id and downloads the weights on first start — which is why `huggingface-hub` is an optional `hub` extra:

```bash
pip install -e ".[dev,hub]"
python main.py
```

</details>

---

## Project layout

```
main.py                 entrypoint — parses --device/--interim, then serves
├── src/core/
│   ├── config.py       every fixed setting; PROVIDER is the one thing startup rewrites
│   └── logging.py      loguru sinks — stderr plus a daily rotating file
├── src/livecc/
│   ├── app.py          FastAPI app: /health, /info, /ws, demo page
│   ├── engine.py       sherpa-onnx wrapper, CUDA preload, CPU fallback
│   └── session.py      the chunking loop — model-agnostic
├── src/utils/
│   └── itn.py          Bengali spelled-out numerals → digits
└── static/index.html   the demo page
```

---

## Under the hood

<details open>
<summary><b>The model</b></summary>

A [sherpa-onnx streaming Zipformer](https://huggingface.co/csukuangfj2/sherpa-onnx-streaming-zipformer-bn-vosk-2026-02-09) transducer (Apache-2.0 upstream), loaded directly into the process that owns the WebSocket. No separate model server, no HTTP hop, no audio decoding.

</details>

<details open>
<summary><b>Why numbers get rewritten</b></summary>

The checkpoint always spells numbers out (`আটশো দুই`) while real Bengali transcripts write digits (`802`). On this project's FLEURS benchmark, **220 of 242** digit-bearing references used ASCII digits and **none** of 1322 hypotheses contained a digit at all — a formatting gap accounting for **38% of all word errors**, despite digit-bearing utterances being only 18% of the corpus.

[`src/utils/itn.py`](src/utils/itn.py) closes it with a strict allowlist: any token not recognized as a numeral ends the run and passes through byte-identical. The failure mode is *"did nothing"*, never *"mangled a sentence"*.

</details>

---

## Known limits

> [!WARNING]
> - **Fixed-offset chunking.** A word straddling a boundary can be clipped (`হ্যাজনেল` instead of `হ্যাজনেলট`). The cut cannot wait for a pause it has not heard yet.
> - **Interim captions re-transcribe** the whole in-progress chunk rather than decoding incrementally.
> - **Bengali only.**

---

## Tags

| Tag | |
|:--|:--|
| `latest`, `0.2.0` | Current — CPU and CUDA in one image, ~2.2 GB download |
| `0.1.0` | Superseded; configured by environment variables instead of flags |

<div align="center">
<br>

**[Docker Hub](https://hub.docker.com/r/sayedshaun/bangla-live-cc)** · built on **[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)**

</div>
