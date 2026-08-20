"""The live-caption chunking loop, independent of what does the transcribing."""

from typing import Awaitable, Callable

from fastapi import WebSocket, WebSocketDisconnect

PCM_SAMPLE_WIDTH_BYTES = 2

Transcriber = Callable[[bytes, int], Awaitable[str]]


def seconds_to_bytes(seconds: float, sample_rate: int) -> int:
    """Bytes of 16-bit mono PCM in `seconds` of audio."""
    return int(sample_rate * seconds) * PCM_SAMPLE_WIDTH_BYTES


async def run_live_cc_session(
    websocket: WebSocket,
    transcribe: Transcriber,
    input_sample_rate: int,
    chunk_seconds: float,
    interim_interval_seconds: float,
) -> None:
    """Consume 16-bit PCM off `websocket`, emitting captions until it closes.

    Every `interim_interval_seconds` the in-progress chunk is re-transcribed
    as an interim caption (is_final false); every `chunk_seconds` the chunk
    finalizes (is_final true) and the buffer resets. The caller has already
    accepted the connection.
    """
    chunk_byte_target = seconds_to_bytes(chunk_seconds, input_sample_rate)
    interim_byte_step = seconds_to_bytes(interim_interval_seconds, input_sample_rate)

    buffer = bytearray()
    next_interim_at = interim_byte_step

    async def emit_caption(segment: bytes, is_final: bool) -> None:
        text = await transcribe(segment, input_sample_rate)
        await websocket.send_json({"text": text, "is_final": is_final})

    try:
        while True:
            chunk = await websocket.receive_bytes()
            buffer.extend(chunk)

            while len(buffer) >= chunk_byte_target:
                segment = bytes(buffer[:chunk_byte_target])
                del buffer[:chunk_byte_target]
                await emit_caption(segment, is_final=True)
                next_interim_at = interim_byte_step

            if interim_byte_step > 0 and len(buffer) >= next_interim_at:
                await emit_caption(bytes(buffer), is_final=False)
                next_interim_at += interim_byte_step
    except WebSocketDisconnect:
        pass
