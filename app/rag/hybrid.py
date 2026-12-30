"""Combine keyword and vector search with Reciprocal Rank Fusion."""

import sys

from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient

from app.rag.bm25 import BM25Index
from app.rag.chunker import Chunk, load_chunks
from app.rag.embedder import EmbeddingError, embed_texts, format_query
from app.rag.retriever import TOP_K
from app.rag.vector_store import QDRANT_DIR, build_collection, search_collection

CANDIDATES = 20  # how many results each search contributes
RRF_K = 60  # softens the gap between neighbouring ranks


class HybridResult(BaseModel):
    chunk: Chunk
    score: float
    vector_rank: int | None = None
    bm25_rank: int | None = None


def fuse(
    vector_chunks: list[Chunk], bm25_chunks: list[Chunk], top_k: int = TOP_K
) -> list[HybridResult]:
    """Each list gives a chunk 1 / (RRF_K + rank). Add them up."""
    merged: dict[str, HybridResult] = {}
    for field, chunks in (("vector_rank", vector_chunks), ("bm25_rank", bm25_chunks)):
        for rank, chunk in enumerate(chunks, start=1):
            result = merged.setdefault(
                chunk.chunk_id, HybridResult(chunk=chunk, score=0.0)
            )
            result.score += 1 / (RRF_K + rank)
            setattr(result, field, rank)
    ranked = sorted(merged.values(), key=lambda result: result.score, reverse=True)
    return ranked[:top_k]


def hybrid_search(question: str, top_k: int = TOP_K) -> list[HybridResult]:
    """Run both searches and fuse their rankings."""
    if not question.strip():
        raise ValueError("The question is empty.")
    client = QdrantClient(path=str(QDRANT_DIR))
    try:
        build_collection(client)
        query_vector = embed_texts([format_query(question)])[0]
        vector_results = search_collection(client, query_vector, CANDIDATES)
    finally:
        client.close()
    keyword_results = BM25Index(load_chunks()).search(question, CANDIDATES)
    return fuse(
        [result.chunk for result in vector_results],
        [chunk for chunk, _ in keyword_results],
        top_k,
    )


def main() -> int:
    try:
        results = hybrid_search(" ".join(sys.argv[1:]))
    except (
        EmbeddingError, ValidationError, ValueError, LookupError, RuntimeError, OSError
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    for number, result in enumerate(results, start=1):
        print(
            f"{number}. {result.score:.4f} | vector #{result.vector_rank or '-'} | "
            f"bm25 #{result.bm25_rank or '-'} | {result.chunk.chunk_id} | "
            f"{result.chunk.heading}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())