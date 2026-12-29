"""Day 5 — Markdown scorecard report generator for AI Mock Interview Coach."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from evaluator import EvaluationResult
from speech_radar import AudioMetrics, TranscriptMetrics


@dataclass(frozen=True)
class QuestionResult:
    index: int
    question: str
    transcript: str
    audio_metrics: AudioMetrics | None
    transcript_metrics: TranscriptMetrics
    evaluation: EvaluationResult | None


def slugify_role(role_title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (role_title or "interview").lower()).strip("-")
    return slug[:40] or "interview"


def render_markdown_report(
    role_title: str,
    results: list[QuestionResult],
    *,
    generated_at: datetime | None = None,
) -> str:
    """Render a full session scorecard as clean GitHub-flavored Markdown."""
    ts = generated_at or datetime.now()
    scored = [r.evaluation for r in results if r.evaluation is not None]

    lines: list[str] = [
        f"# Mock Interview Scorecard — {role_title}",
        "",
        f"- **Date:** {ts.strftime('%Y-%m-%d %H:%M')}",
        f"- **Questions completed:** {len(results)}",
    ]

    if scored:
        avg_overall = sum(e.overall_score for e in scored) / len(scored)
        avg_clarity = sum(e.clarity for e in scored) / len(scored)
        avg_star = sum(e.star_structure for e in scored) / len(scored)
        avg_tech = sum(e.technical_accuracy for e in scored) / len(scored)
        avg_conf = sum(e.confidence for e in scored) / len(scored)
        lines.extend(
            [
                f"- **Average Overall Score:** **{avg_overall:.1f} / 10**",
                "",
                "## Score Summary",
                "",
                "| Clarity | STAR Structure | Technical Accuracy | Confidence | Overall |",
                "| :---: | :---: | :---: | :---: | :---: |",
                f"| {avg_clarity:.1f}/10 | {avg_star:.1f}/10 | {avg_tech:.1f}/10 | {avg_conf:.1f}/10 | **{avg_overall:.1f}/10** |",
            ]
        )

    lines.extend(["", "## Question-by-Question Breakdown", ""])

    for r in results:
        lines.append(f"### Q{r.index}: {r.question}")
        lines.append("")
        lines.append(f"**Your Answer:** {r.transcript or '_(empty)_'}")
        lines.append("")

        tm = r.transcript_metrics
        radar_parts = [
            f"Words: `{tm.word_count}`",
            f"Pace: `{tm.wpm:.1f} WPM` ({tm.pace_label})",
            f"Fillers: `{tm.filler_total}`"
            + (f" {tm.filler_counts}" if tm.filler_counts else ""),
        ]
        if r.audio_metrics is not None:
            am = r.audio_metrics
            radar_parts.extend(
                [
                    f"Duration: `{am.total_duration_sec:.1f}s`",
                    f"Silence: `{am.silence_ratio * 100:.1f}%`",
                    f"Long pauses: `{am.long_pause_count}` (max `{am.longest_pause_sec:.1f}s`)",
                ]
            )
        lines.append("**Speech Radar:** " + " · ".join(radar_parts))
        lines.append("")

        if r.evaluation is not None:
            ev = r.evaluation
            lines.append(
                f"**Scores:** Clarity `{ev.clarity}/10` · STAR `{ev.star_structure}/10` · "
                f"Technical `{ev.technical_accuracy}/10` · Confidence `{ev.confidence}/10` · "
                f"**Overall `{ev.overall_score:.1f}/10`**"
            )
            lines.append("")
            if ev.strengths:
                lines.append("**Strengths:**")
                for s in ev.strengths:
                    lines.append(f"- {s}")
                lines.append("")
            if ev.improvements:
                lines.append("**Improvements:**")
                for imp in ev.improvements:
                    lines.append(f"- {imp}")
                lines.append("")
            if ev.rewritten_answer:
                lines.append("**Upgraded Spoken Rewrite:**")
                lines.append(f"> {ev.rewritten_answer}")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def save_markdown_report(
    role_title: str,
    results: list[QuestionResult],
    *,
    reports_dir: Path | None = None,
    generated_at: datetime | None = None,
) -> Path:
    """Write the session scorecard to ``reports/<timestamp>_<role>.md``."""
    ts = generated_at or datetime.now()
    out_dir = reports_dir or (Path(__file__).resolve().parent / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{ts.strftime('%Y%m%d_%H%M%S')}_{slugify_role(role_title)}.md"
    path = out_dir / filename
    path.write_text(
        render_markdown_report(role_title, results, generated_at=ts),
        encoding="utf-8",
    )
    return path
