"""Lightweight microphone recorder (16 kHz PCM16 mono WAV, zero extra AI deps)."""

from __future__ import annotations

import io
import threading
import wave
from dataclasses import dataclass


@dataclass(frozen=True)
class RecordingResult:
    pcm_bytes: bytes
    wav_bytes: bytes
    sample_rate: int
    duration_sec: float


def pcm_to_wav(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def record_until_enter(
    *,
    sample_rate: int = 16000,
    device: int | None = None,
    block_frames: int = 512,
) -> RecordingResult:
    """Record mono PCM16 audio from the microphone until the user presses Enter."""
    import sounddevice as sd

    chunks: list[bytes] = []
    lock = threading.Lock()
    stop_event = threading.Event()

    def _callback(indata, frames, time_info, status) -> None:
        if stop_event.is_set():
            return
        with lock:
            chunks.append(bytes(indata))

    with sd.RawInputStream(
        samplerate=sample_rate,
        blocksize=block_frames,
        device=device,
        channels=1,
        dtype="int16",
        callback=_callback,
    ):
        input()  # Block until user hits Enter
        stop_event.set()

    with lock:
        pcm = b"".join(chunks)
    duration = (len(pcm) // 2) / float(sample_rate) if sample_rate > 0 else 0.0
    return RecordingResult(
        pcm_bytes=pcm,
        wav_bytes=pcm_to_wav(pcm, sample_rate=sample_rate),
        sample_rate=sample_rate,
        duration_sec=round(duration, 2),
    )
