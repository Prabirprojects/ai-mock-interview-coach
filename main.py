"""Day 1 CLI entrypoint — role selector, mic capture, and Speech Radar metrics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from questions import resolve_role
from recorder import record_until_enter
from speech_radar import analyze_audio

load_dotenv()

RECORDINGS_DIR = Path(__file__).resolve().parent / "recordings"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _opt_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Mock Interview Coach (Day 1: mic capture + Speech Radar DSP + custom roles)."
    )
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Target role (any custom role, or preset: qa, python, ai_ml, hr).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sample_rate = _int_env("SAMPLE_RATE", 16000)
    mic_device = _opt_int_env("MIC_DEVICE")
    pause_thresh = _float_env("PAUSE_THRESHOLD_SEC", 1.5)
    silence_rms = _float_env("SILENCE_RMS_THRESHOLD", 350.0)

    print("\n=== AI Mock Interview Coach (Day 1: Foundation & Speech Radar) ===")
    raw_role = args.role
    if not raw_role:
        raw_role = input(
            "Enter ANY target role (or preset: qa, python, ai_ml, hr): "
        ).strip()

    spec = resolve_role(raw_role)
    mode_tag = "custom role" if spec.is_custom else f"preset: {spec.preset_key}"
    print(f"\nTrack : {spec.role_title} ({mode_tag})")
    print(f"Q1    : {spec.questions[0]}\n")

    input("Press [Enter] when ready to start speaking...")
    print("Recording... speak your answer, then press [Enter] to stop.")
    rec = record_until_enter(sample_rate=sample_rate, device=mic_device)

    metrics = analyze_audio(
        rec.pcm_bytes,
        sample_rate=sample_rate,
        silence_rms_threshold=silence_rms,
        pause_threshold_sec=pause_thresh,
    )

    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    out_wav = RECORDINGS_DIR / "day1_sample.wav"
    out_wav.write_bytes(rec.wav_bytes)

    print("\n--- Speech Radar (Audio Metrics) ---")
    print(f"  Total duration : {metrics.total_duration_sec:.2f}s")
    print(f"  Active speech  : {metrics.active_speech_sec:.2f}s")
    print(f"  Silence ratio  : {metrics.silence_ratio * 100:.1f}%")
    print(f"  Long pauses    : {metrics.long_pause_count} (>= {pause_thresh:.1f}s)")
    print(f"  Longest pause  : {metrics.longest_pause_sec:.2f}s")
    print(f"  Peak loudness  : RMS {metrics.peak_rms:.1f}")
    print(f"  Saved sample   : {out_wav}")
    print("\nDay 2 next: Cloud STT transcription + filler-word & WPM radar on this recording!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
