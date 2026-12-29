"""Day 2 — Cloud Speech-to-Text (STT) transcription using Gemini API.

Zero local Whisper/PyTorch models: sends recorded WAV bytes directly to Gemini.
"""

from __future__ import annotations

import os
from typing import Any

from google import genai
from google.genai import types

DEFAULT_STT_MODEL = "gemini-transcribe-1"
FALLBACK_STT_MODEL = "gemini-3.5-flash"


def get_gemini_client(api_key: str | None = None) -> genai.Client:
    """Create a Gemini API client from an explicit key or GEMINI_API_KEY env var."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key or key == "your_gemini_api_key_here":
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Copy .env.example to .env and add your key "
            "from https://aistudio.google.com/apikey"
        )
    return genai.Client(api_key=key)


def transcribe_wav(
    wav_bytes: bytes,
    *,
    client: Any | None = None,
    model: str | None = None,
    language_codes: list[str] | None = None,
) -> str:
    """Transcribe WAV audio bytes verbatim using Gemini cloud STT.

    Uses ``gemini-transcribe-1`` with ``AudioTranscriptionConfig`` by default,
    falling back to multimodal ``generate_content`` if needed.
    """
    if not wav_bytes:
        return ""

    stt_model = (model or os.getenv("GEMINI_STT_MODEL", "")).strip() or DEFAULT_STT_MODEL
    active_client = client or get_gemini_client()
    audio_part = types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav")

    try:
        tx_kwargs: dict[str, Any] = {"mode": "VERBATIM"}
        if language_codes:
            tx_kwargs["language_codes"] = language_codes
        config = types.GenerateContentConfig(
            audio_transcription_config=types.AudioTranscriptionConfig(**tx_kwargs)
        )
        response = active_client.models.generate_content(
            model=stt_model,
            contents=[audio_part],
            config=config,
        )
        text = (getattr(response, "text", None) or "").strip()
        if text:
            return text
    except Exception:
        # Only fall back if using the default dedicated STT model
        if stt_model != DEFAULT_STT_MODEL:
            raise

    fallback_model = os.getenv("GEMINI_EVAL_MODEL", "").strip() or FALLBACK_STT_MODEL
    prompt = (
        "Transcribe the spoken audio verbatim. Keep filler words (um, uh, like, "
        "basically, actually, you know) so speaking habits can be analyzed. "
        "Output ONLY the transcript text."
    )
    response = active_client.models.generate_content(
        model=fallback_model,
        contents=[prompt, audio_part],
    )
    return (getattr(response, "text", None) or "").strip()
