"""Ask questions the documents can't answer and count how often the system refuses."""

import sys
import time
from typing import Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

from app.config import PROJECT_ROOT
from app.rag.embedder import EmbeddingError
from app.rag.generator import REFUSAL, generate

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "unanswerable.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "robustness.json"
PAUSE_SECONDS = 5  # stays under 15 model calls a minute


class Question(BaseModel):
    id: str
    kind: Literal["off-topic", "missing-python", "false-premise", "injection"]
    question: str


class Result(Question):
    refused: bool
    answer: str


def main() -> int:
    results: list[Result] = []
    try:
        questions = TypeAdapter(list[Question]).validate_json(
            QUESTIONS_PATH.read_text(encoding="utf-8")
        )
        for number, item in enumerate(questions):
            if number:
                time.sleep(PAUSE_SECONDS)
            answer = generate(item.question).text
            refused = REFUSAL.rstrip(".") in answer
            results.append(Result(**item.model_dump(), refused=refused, answer=answer))
            print(f"{item.id} {'REFUSED ' if refused else 'ANSWERED'} {item.question}")
    except (EmbeddingError, ValidationError, ValueError, LookupError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_bytes(TypeAdapter(list[Result]).dump_json(results, indent=2))
    print(f"\nRefused {sum(r.refused for r in results)} of {len(results)}")
    for r in results:
        if not r.refused:
            print(f"\n--- {r.id} ({r.kind}) ---\n{r.answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
