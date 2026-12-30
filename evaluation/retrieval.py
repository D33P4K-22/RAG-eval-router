"""Compare vector, BM25 and hybrid search on the test questions."""

import json
import sys

from pydantic import BaseModel, ValidationError

from app.config import PROJECT_ROOT
from app.rag.bm25 import BM25Index
from app.rag.chunker import Chunk, load_chunks
from app.rag.embedder import (
    EmbeddingError,
    cosine_similarity,
    embed_texts,
    format_query,
)
from app.rag.hybrid import CANDIDATES, fuse
from app.rag.indexer import fingerprint, load_store, save_store
from app.rag.retriever import load_index
from evaluation.dataset import TestQuestion, load_questions, relevant_ids

TOP_K = 4
QUERY_CACHE = PROJECT_ROOT / "data" / "index" / "query_vectors.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "retrieval.json"


class Score(BaseModel):
    hit_at_1: float  # was the first result correct?
    hit_at_4: float  # was any of the four correct?
    recall_at_4: float  # what share of the correct chunks were found?
    mrr: float  # 1/position of the first correct result


def score_one(ranked_ids: list[str], relevant: set[str]) -> Score:
    top = ranked_ids[:TOP_K]
    first = next((n for n, cid in enumerate(top, start=1) if cid in relevant), None)
    return Score(
        hit_at_1=float(first == 1),
        hit_at_4=float(first is not None),
        recall_at_4=len(relevant.intersection(top)) / len(relevant),
        mrr=1 / first if first else 0.0,
    )


def average(scores: list[Score]) -> Score:
    return Score(
        **{
            name: sum(getattr(s, name) for s in scores) / len(scores)
            for name in Score.model_fields
        }
    )


def query_vectors(questions: list[TestQuestion]) -> list[list[float]]:
    """Embed each question once; later runs cost nothing."""
    store = load_store(QUERY_CACHE)
    texts = [format_query(q.question) for q in questions]
    missing = [t for t in texts if fingerprint(t) not in store.vectors]
    if missing:
        print(f"Embedding {len(missing)} questions...")
        for text, vector in zip(missing, embed_texts(missing), strict=True):
            store.vectors[fingerprint(text)] = vector
        save_store(store, QUERY_CACHE)
    return [store.vectors[fingerprint(t)] for t in texts]


def vector_ranking(
    query: list[float], index: list[tuple[Chunk, list[float]]]
) -> list[Chunk]:
    ranked = sorted(
        index, key=lambda item: cosine_similarity(query, item[1]), reverse=True
    )
    return [chunk for chunk, _ in ranked[:CANDIDATES]]


def main() -> int:
    try:
        questions = load_questions()
        chunks = load_chunks()
        index = load_index()
        vectors = query_vectors(questions)
    except (
        EmbeddingError, ValidationError, ValueError, LookupError, OSError
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    bm25 = BM25Index(chunks)
    scores: dict[str, list[Score]] = {"vector": [], "bm25": [], "hybrid": []}
    details: list[dict[str, object]] = []
    for question, query in zip(questions, vectors, strict=True):
        relevant = relevant_ids(question, chunks)
        by_vector = vector_ranking(query, index)
        by_words = [c for c, _ in bm25.search(question.question, CANDIDATES)]
        rankings = {
            "vector": [c.chunk_id for c in by_vector],
            "bm25": [c.chunk_id for c in by_words],
            "hybrid": [r.chunk.chunk_id for r in fuse(by_vector, by_words, TOP_K)],
        }
        for method, ranked in rankings.items():
            scores[method].append(score_one(ranked, relevant))
        details.append(
            {
                "id": question.id,
                "kind": question.kind,
                "relevant": sorted(relevant),
                **{m: ranked[:TOP_K] for m, ranked in rankings.items()},
            }
        )

    summary = {method: average(values) for method, values in scores.items()}
    print(f"\n{len(questions)} questions, top {TOP_K}")
    print(f"{'method':8}{'hit@1':>8}{'hit@4':>8}{'recall@4':>10}{'mrr':>8}")
    for method, s in summary.items():
        print(
            f"{method:8}{s.hit_at_1:8.2f}{s.hit_at_4:8.2f}"
            f"{s.recall_at_4:10.2f}{s.mrr:8.2f}"
        )

    print("\nhit@4 by question kind")
    for kind in sorted({q.kind for q in questions}):
        picks = [n for n, q in enumerate(questions) if q.kind == kind]
        cells = "  ".join(
            f"{m} {average([v[n] for n in picks]).hit_at_4:.2f}"
            for m, v in scores.items()
        )
        print(f"{kind:11} ({len(picks):2})  {cells}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "summary": {m: s.model_dump() for m, s in summary.items()},
                "questions": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {RESULTS_PATH.relative_to(PROJECT_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
