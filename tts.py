"""Day 4 — Cloud Text-to-Speech (TTS) interviewer voice using Gemini API.

Zero local TTS models: synthesizes interviewer prompts and rewritten answers via
Gemini TTS and plays them back lightly with sounddevice.
"""

from __future__ import annotations

import os
import re
from typing import Any

from google.genai import types

from recorder import pcm_to_wav
from stt import get_gemini_client

DEFAULT_TTS_MODEL = "gemini-3.8-flash-lite-tts"
DEFAULT_TTS_VOICE = "Kore"


def parse_sample_rate(mime_type: str | None, default: int = 24000) -> int:
    """Extract sample rate from MIME strings like 'audio/L16;rate=24000'."""
    if not mime_type:
        return default
    match = re.search(r"rate=(\d+)", mime_type, flags=re.IGNORECASE)
    if match:
        try:
            rate = int(match.group(1))
            if rate > 0:
                return rate
        except ValueError:
            pass
    return default


def extract_audio_payload(response: Any) -> tuple[bytes, str]:
    """Return (raw_audio_bytes, mime_type) from a Gemini generate_content response."""
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            inline = getattr(part, "inline_data", None)
            data = getattr(inline, "data", None) if inline is not None else None
            if data:
                mime = getattr(inline, "mime_type", None) or "audio/L16;rate=24000"
                return bytes(data), str(mime)
    raise ValueError("TTS response contained no audio bytes.")


def synthesize_speech(
    text: str,
    *,
    client: Any | None = None,
    model: str | None = None,
    voice_name: str | None = None,
) -> tuple[bytes, int, bool]:
    """Synthesize speech using Gemini TTS.

    Returns ``(audio_bytes, sample_rate, is_wav)``.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return b"", 24000, False

    tts_model = (model or os.getenv("GEMINI_TTS_MODEL", "")).strip() or DEFAULT_TTS_MODEL
    voice = (voice_name or os.getenv("GEMINI_TTS_VOICE", "")).strip() or DEFAULT_TTS_VOICE
    active_client = client or get_gemini_client()

    config = types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    )
    response = active_client.models.generate_content(
        model=tts_model,
        contents=cleaned,
        config=config,
    )
    raw_bytes, mime_type = extract_audio_payload(response)
    is_wav = raw_bytes[:4] == b"RIFF" or "wav" in mime_type.lower()
    sample_rate = parse_sample_rate(mime_type, default=24000)
    return raw_bytes, sample_rate, is_wav


def to_wav_bytes(audio_bytes: bytes, sample_rate: int, is_wav: bool) -> bytes:
    """Ensure synthesized audio bytes are wrapped as playable WAV bytes."""
    if not audio_bytes:
        return b""
    if is_wav:
        return audio_bytes
    return pcm_to_wav(audio_bytes, sample_rate=sample_rate)


def play_pcm_or_wav(
    audio_bytes: bytes,
    *,
    sample_rate: int = 24000,
    is_wav: bool = False,
    device: int | None = None,
) -> None:
    """Play mono PCM16 (or WAV-wrapped PCM16) audio via sounddevice."""
    if not audio_bytes:
        return

    import io
    import wave

    import sounddevice as sd

    pcm = audio_bytes
    sr = sample_rate
    if is_wav:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sr = wf.getframerate()
            pcm = wf.readframes(wf.getnframes())

    with sd.RawOutputStream(
        samplerate=sr,
        channels=1,
        dtype="int16",
        device=device,
    ) as stream:
        stream.write(pcm)


def speak_text(
    text: str,
    *,
    enabled: bool = True,
    client: Any | None = None,
    device: int | None = None,
) -> bytes:
    """Synthesize and optionally play speech; returns WAV bytes for saving."""
    if not enabled or not (text or "").strip():
        return b""
    audio_bytes, sample_rate, is_wav = synthesize_speech(text, client=client)
    play_pcm_or_wav(audio_bytes, sample_rate=sample_rate, is_wav=is_wav, device=device)
    return to_wav_bytes(audio_bytes, sample_rate, is_wav)
