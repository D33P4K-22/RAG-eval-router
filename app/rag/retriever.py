"""Find the chunks whose meaning is closest to a question."""

import sys

from pydantic import BaseModel, ValidationError

from app.rag.chunker import Chunk, load_chunks
from app.rag.embedder import (
    EmbeddingError,
    cosine_similarity,
    embed_texts,
    format_query,
)
from app.rag.indexer import document_text, fingerprint, load_store

TOP_K = 4


class SearchResult(BaseModel):
    chunk: Chunk
    score: float


def load_index() -> list[tuple[Chunk, list[float]]]:
    """Pair every chunk with its saved vector."""
    store = load_store()
    index: list[tuple[Chunk, list[float]]] = []
    for chunk in load_chunks():
        vector = store.vectors.get(fingerprint(document_text(chunk)))
        if vector is None:
            raise LookupError(
                f"No vector for {chunk.chunk_id}. Run: python -m app.rag.indexer"
            )
        index.append((chunk, vector))
    return index


def search(question: str, top_k: int = TOP_K) -> list[SearchResult]:
    """Return the top_k chunks most similar to the question, best first."""
    if not question.strip():
        raise ValueError("The question is empty.")
    index = load_index()  # fail early, before spending an API request
    query_vector = embed_texts([format_query(question)])[0]
    results = [
        SearchResult(chunk=chunk, score=cosine_similarity(query_vector, vector))
        for chunk, vector in index
    ]
    results.sort(key=lambda result: result.score, reverse=True)
    return results[:top_k]


def main() -> int:
    question = " ".join(sys.argv[1:])
    try:
        results = search(question)
    except (EmbeddingError, ValidationError, ValueError, LookupError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"{rank}. {result.score:.3f} | {chunk.chunk_id} | {chunk.heading}")
    return 0


if __name__ == "__main__":
    sys.exit(main())