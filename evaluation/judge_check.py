"""Test the tester: can the judge catch answers that are deliberately bad?"""

import sys

from pydantic import ValidationError

from app.rag.embedder import EmbeddingError, cosine_similarity
from app.rag.retriever import TOP_K, SearchResult, load_index
from evaluation.answers import judge
from evaluation.dataset import load_questions
from evaluation.retrieval import query_vectors

# Hand-written inputs for testing the judge. They are not system results.
CASES = {
    "correct": "Run: python -m venv tutorial-env [1]",
    "made-up": (
        "Run: python -m venv tutorial-env [1]. This also installs NumPy and "
        "pandas automatically and uploads the environment to PyPI [1]."
    ),
    "off-topic": "A tuple is an immutable sequence of values [1].",
}


def main() -> int:
    try:
        question = load_questions()[0]
        query = query_vectors([question])[0]
        sources = sorted(
            (
                SearchResult(chunk=chunk, score=cosine_similarity(query, vector))
                for chunk, vector in load_index()
            ),
            key=lambda result: result.score,
            reverse=True,
        )[:TOP_K]
        print(f"Question: {question.question}")
        for name, answer in CASES.items():
            verdict = judge(question.question, answer, sources)
            print(
                f"{name:10} faithfulness {verdict.faithfulness} | "
                f"relevance {verdict.relevance}"
            )
    except (
        EmbeddingError, ValidationError, ValueError, LookupError, OSError
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
