"""Decide whether a question needs the cheap model or the strong one."""

import re
import sys
from typing import Literal

from pydantic import BaseModel

CHEAP_MODEL = "gemini-3.5-flash-lite"
STRONG_MODEL = "gemini-3.8-flash"

LONG_QUESTION_WORDS = 25
STRONG_SCORE = 2  # signals needed before we spend a strong-model call

REASONING_PATTERN = re.compile(
    r"\b(compare|difference|differ|versus|vs|why|trade-?offs?|design|debug|"
    r"pros and cons|when should)\b",
    re.IGNORECASE,
)
MULTI_PART_PATTERN = re.compile(
    r"\b(and (how|why|when|what)|as well as|step by step)\b", re.IGNORECASE
)


class RoutingDecision(BaseModel):
    tier: Literal["cheap", "strong"]
    model: str
    score: int
    reasons: list[str]


def route(question: str) -> RoutingDecision:
    """Score simple signals of difficulty. Every decision can be explained."""
    if not question.strip():
        raise ValueError("The question is empty.")
    score = 0
    reasons: list[str] = []
    words = {match.lower() for match in REASONING_PATTERN.findall(question)}
    if words:
        score += 2
        reasons.append(f"reasoning words: {', '.join(sorted(words))}")
    if MULTI_PART_PATTERN.search(question) or question.count("?") > 1:
        score += 1
        reasons.append("more than one part")
    if len(question.split()) > LONG_QUESTION_WORDS:
        score += 1
        reasons.append("long question")
    tier: Literal["cheap", "strong"] = "strong" if score >= STRONG_SCORE else "cheap"
    return RoutingDecision(
        tier=tier,
        model=STRONG_MODEL if tier == "strong" else CHEAP_MODEL,
        score=score,
        reasons=reasons or ["no difficulty signals"],
    )


def main() -> int:
    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else [
        "How do I create a virtual environment?",
        "What is the difference between a list and a tuple?",
        "Why does a default list argument keep its values between calls?",
        "My function returns the wrong total. How do I fix it?",
    ]
    for question in questions:
        try:
            decision = route(question)
        except ValueError as error:
            print(f"ERROR: {error}", file=sys.stderr)
            return 1
        print(f"{decision.tier:6} | {question} ({'; '.join(decision.reasons)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
