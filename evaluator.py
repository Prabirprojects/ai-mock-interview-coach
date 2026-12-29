"""Day 3 — AI Interviewer Evaluator & dynamic question generator (Gemini API)."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from google.genai import types

from speech_radar import AudioMetrics, TranscriptMetrics
from stt import get_gemini_client

DEFAULT_EVAL_MODEL = "gemini-3.5-flash"


@dataclass(frozen=True)
class EvaluationResult:
    clarity: int
    star_structure: int
    technical_accuracy: int
    confidence: int
    overall_score: float
    strengths: list[str] = field(default_factory=list)
    improvements: list[str] = field(default_factory=list)
    rewritten_answer: str = ""


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    match = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return text


def _clamp_score(value: Any, default: int = 5) -> int:
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(1, min(10, n))


def _clean_str_list(value: Any, limit: int = 4) -> list[str]:
    if not isinstance(value, list):
        return []
    out = [str(item).strip() for item in value if str(item).strip()]
    return out[:limit]


def parse_evaluation_json(raw_text: str) -> EvaluationResult:
    """Parse and validate a JSON evaluation payload from the LLM."""
    data = json.loads(_strip_json_fences(raw_text))
    if not isinstance(data, dict):
        raise ValueError("Evaluation payload must be a JSON object.")

    clarity = _clamp_score(data.get("clarity"))
    star_structure = _clamp_score(data.get("star_structure"))
    technical_accuracy = _clamp_score(data.get("technical_accuracy"))
    confidence = _clamp_score(data.get("confidence"))
    overall = round((clarity + star_structure + technical_accuracy + confidence) / 4.0, 1)

    return EvaluationResult(
        clarity=clarity,
        star_structure=star_structure,
        technical_accuracy=technical_accuracy,
        confidence=confidence,
        overall_score=overall,
        strengths=_clean_str_list(data.get("strengths")),
        improvements=_clean_str_list(data.get("improvements")),
        rewritten_answer=str(data.get("rewritten_answer") or "").strip(),
    )


def generate_questions(
    role_title: str,
    *,
    count: int = 5,
    client: Any | None = None,
    model: str | None = None,
) -> list[str]:
    """Generate role-specific interview questions using Gemini JSON output."""
    target = max(1, min(10, count))
    eval_model = (model or os.getenv("GEMINI_EVAL_MODEL", "")).strip() or DEFAULT_EVAL_MODEL
    active_client = client or get_gemini_client()

    prompt = (
        f"Generate {target} practical, interview-ready questions for the role: "
        f"'{role_title}'. Mix core fundamentals, real-world scenarios, and one behavioral "
        "question. Keep each question concise (1-2 sentences) so it sounds natural aloud. "
        'Return ONLY a JSON object of the form {"questions": ["...", ...]}.'
    )
    response = active_client.models.generate_content(
        model=eval_model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    data = json.loads(_strip_json_fences(getattr(response, "text", "") or ""))
    questions = _clean_str_list(data.get("questions"), limit=target)
    if not questions:
        raise ValueError("Model returned no questions.")
    return questions


def evaluate_answer(
    role_title: str,
    question: str,
    transcript: str,
    audio_metrics: AudioMetrics | None = None,
    transcript_metrics: TranscriptMetrics | None = None,
    *,
    client: Any | None = None,
    model: str | None = None,
) -> EvaluationResult:
    """Evaluate a candidate's answer and generate a stronger spoken rewrite."""
    eval_model = (model or os.getenv("GEMINI_EVAL_MODEL", "")).strip() or DEFAULT_EVAL_MODEL
    active_client = client or get_gemini_client()

    radar_summary = "No audio metrics provided (text-only answer)."
    if audio_metrics is not None and transcript_metrics is not None:
        radar_summary = (
            f"Duration: {audio_metrics.total_duration_sec:.1f}s | "
            f"Active speech: {audio_metrics.active_speech_sec:.1f}s | "
            f"Silence: {audio_metrics.silence_ratio * 100:.1f}% | "
            f"Long pauses (>=1.5s): {audio_metrics.long_pause_count} "
            f"(longest {audio_metrics.longest_pause_sec:.1f}s) | "
            f"WPM: {transcript_metrics.wpm:.1f} ({transcript_metrics.pace_label}) | "
            f"Fillers: {transcript_metrics.filler_total} {transcript_metrics.filler_counts}"
        )

    prompt = f"""You are a tough, encouraging senior interviewer coaching a candidate for: {role_title}.

Question: {question}
Candidate Transcript: {transcript or "(empty answer)"}
Speech Radar Metrics: {radar_summary}

Score the answer strictly from 1 to 10 on each dimension:
- clarity: concise, easy to follow, free of rambling or filler overload
- star_structure: logical flow (Situation/Task/Action/Result or direct point + example + takeaway)
- technical_accuracy: factual correctness and role relevance
- confidence: delivery steadiness inferred from pauses, pace, and phrasing

Also provide:
- strengths: 2-3 specific things done well
- improvements: 2-3 specific, actionable fixes
- rewritten_answer: a natural, crisp 45-60 second spoken answer (no markdown bullets) the candidate can practice aloud

Return ONLY valid JSON with keys:
clarity, star_structure, technical_accuracy, confidence, strengths, improvements, rewritten_answer."""

    response = active_client.models.generate_content(
        model=eval_model,
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return parse_evaluation_json(getattr(response, "text", "") or "")
