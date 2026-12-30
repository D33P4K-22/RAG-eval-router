"""Load the test questions and find which chunks answer each one."""

import json
import sys
from collections import Counter
from typing import Literal

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from app.config import PROJECT_ROOT
from app.rag.chunker import Chunk, load_chunks

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "questions.json"


class TestQuestion(BaseModel):
    id: str
    question: str = Field(min_length=1)
    source: str
    evidence: str = Field(min_length=1)  # text a correct chunk must contain
    kind: Literal["direct", "paraphrase", "exact-term"]


def load_questions() -> list[TestQuestion]:
    raw = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    return TypeAdapter(list[TestQuestion]).validate_python(raw)


def relevant_ids(question: TestQuestion, chunks: list[Chunk]) -> set[str]:
    """Labels are text, not chunk numbers, so they survive re-chunking."""
    return {
        chunk.chunk_id
        for chunk in chunks
        if chunk.source == question.source
        and question.evidence in f"{chunk.heading}\n{chunk.text}"
    }


def main() -> int:
    try:
        questions = load_questions()
        chunks = load_chunks()
    except (OSError, ValueError, ValidationError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    unmatched = [q.id for q in questions if not relevant_ids(q, chunks)]
    print(f"Questions: {len(questions)}")
    print(f"By kind: {dict(sorted(Counter(q.kind for q in questions).items()))}")
    print(f"Without a matching chunk: {unmatched}")
    return 1 if unmatched else 0


if __name__ == "__main__":
    sys.exit(main())
