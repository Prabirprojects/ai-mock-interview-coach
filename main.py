"""AI Mock Interview Coach — full headless voice session runner (Days 1–5)."""

from __future__ import annotations

import argparse
import io
import os
import wave
from pathlib import Path

from dotenv import load_dotenv

from evaluator import evaluate_answer, generate_questions
from questions import resolve_role
from recorder import record_until_enter
from reporter import QuestionResult, save_markdown_report
from speech_radar import AudioMetrics, analyze_audio, analyze_transcript
from stt import transcribe_wav
from tts import speak_text

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent
RECORDINGS_DIR = ROOT_DIR / "recordings"
REPORTS_DIR = ROOT_DIR / "reports"


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else default


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


def _opt_int_env(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


def _read_wav_pcm(path: Path) -> tuple[bytes, bytes, int]:
    wav_bytes = path.read_bytes()
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sample_rate = wf.getframerate()
        pcm_bytes = wf.readframes(wf.getnframes())
    return pcm_bytes, wav_bytes, sample_rate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Headless voice AI Mock Interview Coach (STT + Speech Radar + "
            "Gemini Evaluator + TTS + Markdown Scorecards)."
        )
    )
    parser.add_argument(
        "--role",
        type=str,
        default=None,
        help="Target role (any custom role, or preset: qa, python, ai_ml, hr).",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=5,
        help="Number of interview questions to ask (1–10, default: 5).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken TTS interviewer voice (text prompts only).",
    )
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="Type answers instead of recording from the microphone.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Analyze and score an existing single WAV recording.",
    )
    parser.add_argument(
        "--static-questions",
        action="store_true",
        help="Use built-in preset/warm-up questions instead of AI-generated ones.",
    )
    parser.add_argument(
        "--save-audio",
        action="store_true",
        help="Keep recorded answer WAV files inside recordings/.",
    )
    return parser.parse_args(argv)


def _try_speak(text: str, *, enabled: bool, speaker_device: int | None) -> None:
    if not enabled:
        return
    try:
        speak_text(text, enabled=True, device=speaker_device)
    except Exception as exc:
        print(f"  [TTS unavailable: {exc}]")


def _print_radar(audio_metrics: AudioMetrics | None, transcript_metrics) -> None:
    print("\n  --- Speech Radar ---")
    if audio_metrics is not None:
        print(
            f"  Duration : {audio_metrics.total_duration_sec:.1f}s "
            f"(active {audio_metrics.active_speech_sec:.1f}s, "
            f"silence {audio_metrics.silence_ratio * 100:.1f}%)"
        )
        print(
            f"  Pauses   : {audio_metrics.long_pause_count} long "
            f"(longest {audio_metrics.longest_pause_sec:.1f}s)"
        )
    print(
        f"  Pace     : {transcript_metrics.word_count} words · "
        f"{transcript_metrics.wpm:.1f} WPM ({transcript_metrics.pace_label})"
    )
    filler_detail = (
        f" {transcript_metrics.filler_counts}" if transcript_metrics.filler_counts else ""
    )
    print(f"  Fillers  : {transcript_metrics.filler_total}{filler_detail}")


def _print_evaluation(ev) -> None:
    print("\n  --- Coach Scorecard ---")
    print(
        f"  Clarity {ev.clarity}/10 | STAR {ev.star_structure}/10 | "
        f"Technical {ev.technical_accuracy}/10 | Confidence {ev.confidence}/10 | "
        f"OVERALL {ev.overall_score:.1f}/10"
    )
    if ev.strengths:
        print("  Strengths:")
        for s in ev.strengths:
            print(f"    + {s}")
    if ev.improvements:
        print("  Improvements:")
        for imp in ev.improvements:
            print(f"    - {imp}")
    if ev.rewritten_answer:
        print(f"\n  Upgraded Rewrite:\n    \"{ev.rewritten_answer}\"")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sample_rate = _int_env("SAMPLE_RATE", 16000)
    mic_device = _opt_int_env("MIC_DEVICE")
    speaker_device = _opt_int_env("SPEAKER_DEVICE")
    pause_thresh = _float_env("PAUSE_THRESHOLD_SEC", 1.5)
    silence_rms = _float_env("SILENCE_RMS_THRESHOLD", 350.0)
    tts_enabled = not args.no_tts and not args.text_only

    print("\n=== AI Mock Interview Coach (STT + Speech Radar + Evaluator + TTS) ===")
    raw_role = args.role
    if not raw_role:
        raw_role = input(
            "Enter ANY target role (or preset: qa, python, ai_ml, hr): "
        ).strip()

    spec = resolve_role(raw_role)
    count = 1 if args.audio_file else max(1, min(10, args.questions))
    questions = spec.questions[:count]

    if not args.static_questions and not args.audio_file and (spec.is_custom or count > len(questions)):
        try:
            print(f"Generating {count} tailored questions for {spec.role_title}...")
            questions = generate_questions(spec.role_title, count=count)
        except Exception as exc:
            print(f"[Using built-in questions — dynamic generation skipped: {exc}]")

    print(f"\nTrack     : {spec.role_title}")
    print(f"Questions : {len(questions)} | Voice TTS: {'ON' if tts_enabled else 'OFF'}")

    results: list[QuestionResult] = []
    for idx, question in enumerate(questions, start=1):
        print(f"\n{'=' * 60}")
        print(f"Q{idx}: {question}")
        _try_speak(question, enabled=tts_enabled, speaker_device=speaker_device)

        audio_metrics: AudioMetrics | None = None
        transcript = ""

        if args.audio_file:
            pcm, wav_bytes, sr = _read_wav_pcm(args.audio_file)
            audio_metrics = analyze_audio(
                pcm,
                sample_rate=sr,
                silence_rms_threshold=silence_rms,
                pause_threshold_sec=pause_thresh,
            )
            transcript = transcribe_wav(wav_bytes)
            print(f"\n  Transcript: {transcript}")
        elif args.text_only:
            transcript = input("\nType your answer: ").strip()
        else:
            input("\nPress [Enter] to start speaking your answer...")
            print("Recording... press [Enter] to stop.")
            rec = record_until_enter(sample_rate=sample_rate, device=mic_device)
            audio_metrics = analyze_audio(
                rec.pcm_bytes,
                sample_rate=sample_rate,
                silence_rms_threshold=silence_rms,
                pause_threshold_sec=pause_thresh,
            )
            if args.save_audio:
                RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
                (RECORDINGS_DIR / f"q{idx}_answer.wav").write_bytes(rec.wav_bytes)
            print("Transcribing...")
            try:
                transcript = transcribe_wav(rec.wav_bytes)
                print(f"\n  Transcript: {transcript}")
            except Exception as exc:
                print(f"  [STT unavailable: {exc}]")
                transcript = input("  Fallback — type your answer (or leave blank): ").strip()

        duration = audio_metrics.total_duration_sec if audio_metrics else max(1.0, len(transcript.split()) / 2.3)
        transcript_metrics = analyze_transcript(transcript, duration_sec=duration)
        _print_radar(audio_metrics, transcript_metrics)

        evaluation = None
        try:
            print("Evaluating answer...")
            evaluation = evaluate_answer(
                spec.role_title,
                question,
                transcript,
                audio_metrics,
                transcript_metrics,
            )
            _print_evaluation(evaluation)
            if evaluation.rewritten_answer:
                _try_speak(
                    f"Here is a sharper version. {evaluation.rewritten_answer}",
                    enabled=tts_enabled,
                    speaker_device=speaker_device,
                )
        except Exception as exc:
            print(f"  [AI evaluation skipped: {exc}]")

        results.append(
            QuestionResult(
                index=idx,
                question=question,
                transcript=transcript,
                audio_metrics=audio_metrics,
                transcript_metrics=transcript_metrics,
                evaluation=evaluation,
            )
        )

    report_path = save_markdown_report(spec.role_title, results, reports_dir=REPORTS_DIR)
    print(f"\n{'=' * 60}")
    print(f"Session complete! Markdown scorecard saved to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
