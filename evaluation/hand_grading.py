"""Answer new questions into a spreadsheet that a person grades by hand.

    python -m evaluation.hand_grading run     # writes the sheet
    python -m evaluation.hand_grading score   # totals your y/n grades

Add --sheet NAME to keep a separate run, so earlier grades are not touched.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

from pydantic import BaseModel, TypeAdapter, ValidationError

from app.config import PROJECT_ROOT
from app.rag.embedder import EmbeddingError
from app.rag.generator import REFUSAL, generate

QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "human_questions.json"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
PAUSE_SECONDS = 5  # stays under 15 model calls a minute
COLUMNS = [
    "id", "question", "answer", "refused",
    "supported", "complete", "refusal_right", "notes", "passages",
]


class Question(BaseModel):
    id: str
    question: str


def safe_cell(text: str) -> str:
    """Stop a spreadsheet from running text as a formula."""
    return "'" + text if text.startswith(("=", "+", "-", "@")) else text


def run(sheet: Path) -> None:
    if sheet.exists():  # never overwrite grades you have typed
        raise ValueError(f"{sheet.name} already exists. Move it to start again.")
    questions = TypeAdapter(list[Question]).validate_json(
        QUESTIONS_PATH.read_text(encoding="utf-8")
    )
    rows: list[dict[str, str]] = []
    for number, item in enumerate(questions):
        if number:
            time.sleep(PAUSE_SECONDS)
        answer = generate(item.question)
        passages = "\n\n".join(
            f"[{n}] {s.chunk.chunk_id}\n{s.chunk.text}"
            for n, s in enumerate(answer.sources, start=1)
        )
        refused = REFUSAL.rstrip(".") in answer.text
        rows.append(
            {
                "id": item.id,
                "question": safe_cell(item.question),
                "answer": safe_cell(answer.text),
                "refused": "yes" if refused else "no",
                "passages": passages,
            }
        )
        print(f"{item.id} {'refused' if refused else 'answered'}", flush=True)

    sheet.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig lets Excel read special characters correctly.
    with sheet.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {sheet}")


def score(sheet: Path) -> None:
    raw = sheet.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # Excel may re-save in the Windows encoding
        text = raw.decode("cp1252")
    rows = list(csv.DictReader(text.splitlines(keepends=True)))

    totals = {"answered": [0, 0], "refused": [0, 0]}  # [correct, graded]
    ungraded: list[str] = []
    for row in rows:
        refused = row["refused"].strip().lower() == "yes"
        needed = ["refusal_right"] if refused else ["supported", "complete"]
        marks = [(row[name] or "").strip().lower() for name in needed]
        if any(mark not in ("y", "n") for mark in marks):
            ungraded.append(row["id"])
            continue
        group = totals["refused" if refused else "answered"]
        group[0] += all(mark == "y" for mark in marks)
        group[1] += 1

    for name, (correct, graded) in totals.items():
        print(f"{name.title()}: {correct} of {graded} correct")
    if ungraded:
        print(f"Not graded yet: {', '.join(ungraded)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "score"])
    parser.add_argument("--sheet", default="hand_grading", help="file name, no .csv")
    args = parser.parse_args()
    sheet = RESULTS_DIR / f"{args.sheet}.csv"
    try:
        run(sheet) if args.action == "run" else score(sheet)
    except (EmbeddingError, ValidationError, ValueError, LookupError, KeyError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
