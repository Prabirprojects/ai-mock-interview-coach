"""Pure-Python Speech Radar: detects pauses, silence %, speaking pace (WPM), and filler words.

Zero external AI models or heavy dependencies (no PyTorch, no NumPy, no librosa).
"""

from __future__ import annotations

import array
import math
import re
from dataclasses import dataclass, field

# Common spoken filler words / hedges (lowercased)
FILLER_PATTERNS: tuple[str, ...] = (
    "um",
    "uh",
    "erm",
    "hmm",
    "like",
    "basically",
    "actually",
    "literally",
    "you know",
    "kind of",
    "sort of",
    "i mean",
    "so yeah",
)


@dataclass(frozen=True)
class AudioMetrics:
    total_duration_sec: float
    active_speech_sec: float
    silence_ratio: float
    long_pause_count: int
    longest_pause_sec: float
    peak_rms: float


@dataclass(frozen=True)
class TranscriptMetrics:
    word_count: int
    wpm: float
    pace_label: str
    filler_total: int
    filler_counts: dict[str, int] = field(default_factory=dict)


def rms_pcm16(raw_chunk: bytes) -> float:
    """Compute RMS loudness of a 16-bit signed mono PCM chunk."""
    if not raw_chunk:
        return 0.0
    usable = len(raw_chunk) - (len(raw_chunk) % 2)
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(raw_chunk[:usable])
    if not samples:
        return 0.0
    total = sum(s * s for s in samples)
    return math.sqrt(total / len(samples))


def analyze_audio(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 50,
    silence_rms_threshold: float = 350.0,
    pause_threshold_sec: float = 1.5,
) -> AudioMetrics:
    """Analyze raw PCM16 mono audio for active speech duration, silence %, and long pauses."""
    bytes_per_sample = 2
    total_samples = len(pcm_bytes) // bytes_per_sample
    total_duration = total_samples / float(sample_rate) if sample_rate > 0 else 0.0
    if total_samples == 0:
        return AudioMetrics(0.0, 0.0, 1.0, 0, 0.0, 0.0)

    chunk_bytes = max(2, int(sample_rate * (frame_ms / 1000.0)) * bytes_per_sample)
    frame_sec = chunk_bytes / float(sample_rate * bytes_per_sample)

    active_sec = 0.0
    peak_rms = 0.0
    long_pauses = 0
    longest_pause = 0.0
    cur_silence_sec = 0.0
    heard_speech = False

    for offset in range(0, len(pcm_bytes), chunk_bytes):
        chunk = pcm_bytes[offset : offset + chunk_bytes]
        if len(chunk) < 2:
            break
        rms = rms_pcm16(chunk)
        if rms > peak_rms:
            peak_rms = rms
        if rms >= silence_rms_threshold:
            if heard_speech and cur_silence_sec > 0.0:
                if cur_silence_sec >= pause_threshold_sec:
                    long_pauses += 1
                if cur_silence_sec > longest_pause:
                    longest_pause = cur_silence_sec
            heard_speech = True
            cur_silence_sec = 0.0
            active_sec += frame_sec
        else:
            if heard_speech:
                cur_silence_sec += frame_sec

    # Note: ignore trailing silence after the user stops talking
    active_sec = min(total_duration, active_sec)
    silence_ratio = max(0.0, min(1.0, 1.0 - (active_sec / total_duration))) if total_duration > 0 else 1.0
    return AudioMetrics(
        total_duration_sec=round(total_duration, 2),
        active_speech_sec=round(active_sec, 2),
        silence_ratio=round(silence_ratio, 3),
        long_pause_count=long_pauses,
        longest_pause_sec=round(longest_pause, 2),
        peak_rms=round(peak_rms, 1),
    )


def analyze_transcript(text: str, duration_sec: float) -> TranscriptMetrics:
    """Calculate speaking pace (WPM) and count filler words in a transcript."""
    cleaned = (text or "").strip()
    words = re.findall(r"[A-Za-z0-9']+", cleaned)
    word_count = len(words)
    minutes = duration_sec / 60.0 if duration_sec > 0 else 0.0
    wpm = (word_count / minutes) if minutes > 0 else 0.0

    if wpm == 0:
        pace_label = "no speech"
    elif wpm < 110:
        pace_label = "slow (aim 125–155 WPM)"
    elif wpm <= 160:
        pace_label = "ideal"
    else:
        pace_label = "fast (aim 125–155 WPM)"

    lowered = cleaned.lower()
    counts: dict[str, int] = {}
    for phrase in FILLER_PATTERNS:
        pattern = rf"\b{re.escape(phrase)}\b"
        hits = len(re.findall(pattern, lowered))
        if hits > 0:
            counts[phrase] = hits

    return TranscriptMetrics(
        word_count=word_count,
        wpm=round(wpm, 1),
        pace_label=pace_label,
        filler_total=sum(counts.values()),
        filler_counts=counts,
    )
