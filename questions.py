"""Question packs & custom-role resolver for AI Mock Interview Coach."""

from __future__ import annotations

from dataclasses import dataclass

PRESET_QUESTIONS: dict[str, tuple[str, list[str]]] = {
    "qa": (
        "Manual Test Engineer (Fresher)",
        [
            "Explain the difference between Smoke Testing and Sanity Testing with a real example.",
            "Walk me through the Bug Life Cycle from finding a defect to closing it.",
            "What is the difference between Severity and Priority? Give an example of high severity but low priority.",
            "How would you design test cases for a login page?",
            "Explain Regression Testing vs Retesting.",
        ],
    ),
    "python": (
        "Python & SQL Developer (Fresher)",
        [
            "What is the difference between a list, tuple, and set in Python?",
            "Explain how Python dictionaries work under the hood and why lookups are O(1) on average.",
            "What is the difference between INNER JOIN, LEFT JOIN, and RIGHT JOIN in SQL?",
            "Explain decorators in Python with a practical use case.",
            "How would you find the second highest salary in a SQL Employees table?",
        ],
    ),
    "ai_ml": (
        "AI / ML Engineer (Fresher)",
        [
            "Explain overfitting vs underfitting and two ways to prevent overfitting.",
            "When would you choose Recall over Precision in a classification problem?",
            "What is Retrieval-Augmented Generation (RAG) and why is it better than stuffing everything in a prompt?",
            "Explain the difference between supervised, unsupervised, and reinforcement learning.",
            "Walk me through one AI or ML project you built and the biggest challenge you solved.",
        ],
    ),
    "hr": (
        "HR / Behavioral (Fresher)",
        [
            "Tell me about yourself in under 60 seconds.",
            "Describe a time you got stuck on a difficult problem and how you resolved it.",
            "Why should we hire you as a fresher over someone with more experience?",
            "Tell me about a mistake you made on a project and what you learned from it.",
            "Where do you see yourself in the next two years?",
        ],
    ),
}

_ALIASES = {
    "qa": "qa",
    "manual testing": "qa",
    "manual test engineer": "qa",
    "tester": "qa",
    "python": "python",
    "sql": "python",
    "python developer": "python",
    "ai": "ai_ml",
    "ml": "ai_ml",
    "ai/ml": "ai_ml",
    "ai_ml": "ai_ml",
    "hr": "hr",
    "behavioral": "hr",
}


@dataclass(frozen=True)
class RoleSpec:
    role_title: str
    preset_key: str | None
    questions: list[str]
    is_custom: bool


def resolve_role(raw_input: str) -> RoleSpec:
    """Resolve a user-typed role into either a preset bank or a custom role spec.

    Custom roles start with universal warm-up questions on Day 1 and switch to
    AI-generated role-specific questions starting Day 3.
    """
    cleaned = (raw_input or "").strip()
    if not cleaned:
        title, qs = PRESET_QUESTIONS["hr"]
        return RoleSpec(role_title=title, preset_key="hr", questions=list(qs), is_custom=False)

    key = _ALIASES.get(cleaned.lower())
    if key and key in PRESET_QUESTIONS:
        title, qs = PRESET_QUESTIONS[key]
        return RoleSpec(role_title=title, preset_key=key, questions=list(qs), is_custom=False)

    return RoleSpec(
        role_title=cleaned,
        preset_key=None,
        questions=[
            f"Walk me through your background and why you're applying for the {cleaned} role.",
            f"What are the most important fundamentals someone needs to succeed as a {cleaned}?",
            f"Describe a project or task that best prepares you for {cleaned}.",
            f"How do you approach debugging or troubleshooting a problem you've never seen before?",
            f"Tell me about a time you learned a new tool or skill quickly under pressure.",
        ],
        is_custom=True,
    )
