"""Unit tests for STT, Evaluator, TTS, Markdown Reporter, and CLI args (mocked APIs)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from evaluator import evaluate_answer, generate_questions, parse_evaluation_json
from main import parse_args
from recorder import pcm_to_wav
from reporter import QuestionResult, render_markdown_report, save_markdown_report
from speech_radar import analyze_audio, analyze_transcript
from stt import transcribe_wav
from tts import extract_audio_payload, parse_sample_rate, synthesize_speech, to_wav_bytes


class _FakeModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(**kwargs)


class _FakeClient:
    def __init__(self, handler) -> None:
        self.models = _FakeModels(handler)


class TestSTT(unittest.TestCase):
    def test_transcribe_wav_primary_model(self) -> None:
        client = _FakeClient(lambda **_: SimpleNamespace(text="Um I tested the API."))
        out = transcribe_wav(pcm_to_wav(b"\x00\x00" * 160), client=client)
        self.assertEqual(out, "Um I tested the API.")
        self.assertEqual(client.models.calls[0]["model"], "gemini-transcribe-1")

    def test_transcribe_wav_falls_back_on_error(self) -> None:
        def _handler(**kwargs):
            if kwargs["model"] == "gemini-transcribe-1":
                raise RuntimeError("primary unavailable")
            return SimpleNamespace(text="Fallback transcript uh works.")

        client = _FakeClient(_handler)
        out = transcribe_wav(pcm_to_wav(b"\x00\x00" * 160), client=client)
        self.assertEqual(out, "Fallback transcript uh works.")
        self.assertEqual(len(client.models.calls), 2)

    def test_transcribe_empty_returns_blank(self) -> None:
        self.assertEqual(transcribe_wav(b""), "")


class TestEvaluator(unittest.TestCase):
    def test_parse_evaluation_json_fenced_and_clamped(self) -> None:
        raw = """```json
        {
          "clarity": 12,
          "star_structure": 7,
          "technical_accuracy": 8,
          "confidence": 0,
          "strengths": ["Clear example", "Good terminology"],
          "improvements": ["Cut filler words"],
          "rewritten_answer": "I used smoke testing to verify core flows before QA."
        }
        ```"""
        ev = parse_evaluation_json(raw)
        self.assertEqual(ev.clarity, 10)
        self.assertEqual(ev.confidence, 1)
        self.assertAlmostEqual(ev.overall_score, 6.5)
        self.assertEqual(len(ev.strengths), 2)

    def test_generate_questions(self) -> None:
        payload = json.dumps({"questions": ["Q1?", "Q2?", "Q3?"]})
        client = _FakeClient(lambda **_: SimpleNamespace(text=payload))
        qs = generate_questions("Data Engineer", count=3, client=client)
        self.assertEqual(qs, ["Q1?", "Q2?", "Q3?"])

    def test_evaluate_answer_end_to_end_mocked(self) -> None:
        payload = json.dumps(
            {
                "clarity": 8,
                "star_structure": 7,
                "technical_accuracy": 9,
                "confidence": 8,
                "strengths": ["Accurate"],
                "improvements": ["Pause less"],
                "rewritten_answer": "Smoke testing checks build stability first.",
            }
        )
        client = _FakeClient(lambda **_: SimpleNamespace(text=payload))
        am = analyze_audio(b"\x00\x00" * 16000)
        tm = analyze_transcript("Smoke testing checks the build.", duration_sec=2.0)
        ev = evaluate_answer("QA Engineer", "Smoke vs Sanity?", "Smoke testing checks the build.", am, tm, client=client)
        self.assertEqual(ev.overall_score, 8.0)


class TestTTS(unittest.TestCase):
    def test_parse_sample_rate(self) -> None:
        self.assertEqual(parse_sample_rate("audio/L16;rate=24000"), 24000)
        self.assertEqual(parse_sample_rate("audio/pcm; rate=16000"), 16000)
        self.assertEqual(parse_sample_rate(None, default=22050), 22050)

    def test_synthesize_and_wrap_wav(self) -> None:
        pcm = b"\x01\x02" * 100
        fake_resp = SimpleNamespace(
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(
                        parts=[
                            SimpleNamespace(
                                inline_data=SimpleNamespace(
                                    data=pcm,
                                    mime_type="audio/L16;rate=24000",
                                )
                            )
                        ]
                    )
                )
            ]
        )
        raw, mime = extract_audio_payload(fake_resp)
        self.assertEqual(raw, pcm)
        self.assertIn("24000", mime)

        client = _FakeClient(lambda **_: fake_resp)
        data, sr, is_wav = synthesize_speech("Tell me about yourself.", client=client)
        self.assertEqual(sr, 24000)
        self.assertFalse(is_wav)
        wav = to_wav_bytes(data, sr, is_wav)
        self.assertTrue(wav.startswith(b"RIFF"))


class TestReporterAndCLI(unittest.TestCase):
    def test_render_and_save_markdown_report(self) -> None:
        ev = parse_evaluation_json(
            json.dumps(
                {
                    "clarity": 8,
                    "star_structure": 8,
                    "technical_accuracy": 9,
                    "confidence": 7,
                    "strengths": ["Structured"],
                    "improvements": ["Shorter intro"],
                    "rewritten_answer": "Tight answer here.",
                }
            )
        )
        qr = QuestionResult(
            index=1,
            question="Explain Smoke vs Sanity.",
            transcript="Smoke checks build stability.",
            audio_metrics=None,
            transcript_metrics=analyze_transcript("Smoke checks build stability.", duration_sec=2.0),
            evaluation=ev,
        )
        ts = datetime(2026, 12, 29, 16, 0, 0)
        md = render_markdown_report("QA Engineer", [qr], generated_at=ts)
        self.assertIn("# Mock Interview Scorecard — QA Engineer", md)
        self.assertIn("**8.0 / 10**", md)
        self.assertIn("Tight answer here.", md)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown_report("QA Engineer", [qr], reports_dir=Path(tmp), generated_at=ts)
            self.assertTrue(path.exists())
            self.assertEqual(path.name, "20261229_160000_qa-engineer.md")

    def test_parse_args(self) -> None:
        args = parse_args(["--role", "qa", "--questions", "3", "--no-tts", "--text-only"])
        self.assertEqual(args.role, "qa")
        self.assertEqual(args.questions, 3)
        self.assertTrue(args.no_tts)
        self.assertTrue(args.text_only)


if __name__ == "__main__":
    unittest.main()
