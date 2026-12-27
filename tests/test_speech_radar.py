"""Unit tests for Day 1 Speech Radar DSP and custom role resolver."""

from __future__ import annotations

import math
import struct
import unittest

from questions import resolve_role
from speech_radar import analyze_audio, analyze_transcript


def _tone_pcm(duration_sec: float, amp: int, freq: float = 220.0, sr: int = 16000) -> bytes:
    n = int(duration_sec * sr)
    samples = [int(amp * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)]
    return struct.pack(f"<{n}h", *samples)


def _silence_pcm(duration_sec: float, sr: int = 16000) -> bytes:
    n = int(duration_sec * sr)
    return b"\x00\x00" * n


class TestSpeechRadar(unittest.TestCase):
    def test_analyze_audio_detects_long_pause(self) -> None:
        # 1.0s speech -> 2.0s silence -> 1.0s speech
        pcm = _tone_pcm(1.0, 5000) + _silence_pcm(2.0) + _tone_pcm(1.0, 5000)
        m = analyze_audio(pcm, sample_rate=16000, pause_threshold_sec=1.5)
        self.assertAlmostEqual(m.total_duration_sec, 4.0, places=1)
        self.assertEqual(m.long_pause_count, 1)
        self.assertGreaterEqual(m.longest_pause_sec, 1.9)
        self.assertGreater(m.active_speech_sec, 1.8)

    def test_analyze_audio_empty(self) -> None:
        m = analyze_audio(b"")
        self.assertEqual(m.total_duration_sec, 0.0)
        self.assertEqual(m.long_pause_count, 0)

    def test_analyze_transcript_fillers_and_wpm(self) -> None:
        text = "Um basically I worked on uh a Python project, like you know, testing APIs."
        tm = analyze_transcript(text, duration_sec=6.0)
        self.assertEqual(tm.word_count, 14)
        self.assertEqual(tm.filler_total, 5)  # um, basically, uh, like, you know
        self.assertEqual(tm.filler_counts["um"], 1)
        self.assertEqual(tm.filler_counts["you know"], 1)
        self.assertEqual(tm.pace_label, "ideal")

    def test_resolve_role_preset_and_custom(self) -> None:
        qa = resolve_role("qa")
        self.assertFalse(qa.is_custom)
        self.assertEqual(qa.preset_key, "qa")
        self.assertGreaterEqual(len(qa.questions), 5)

        custom = resolve_role("Backend Node.js Developer")
        self.assertTrue(custom.is_custom)
        self.assertEqual(custom.role_title, "Backend Node.js Developer")
        self.assertIn("Backend Node.js Developer", custom.questions[0])


if __name__ == "__main__":
    unittest.main()
