"""The full request path: cache, route, retrieve, generate, store, log."""

import logging
import sqlite3
import sys
import time

import redis
from pydantic import BaseModel, ValidationError
from qdrant_client import QdrantClient

from app.cache import CacheEntry, SemanticCache, connect
from app.demo import get_demo_settings
from app.rag.embedder import EmbeddingError, embed_texts, format_query
from app.rag.generator import REFUSAL, answer_from
from app.rag.retriever import SearchResult
from app.rag.vector_store import QDRANT_DIR, ensure_collection, search_collection
from app.router import CHEAP_MODEL, route
from app.tracking import log_request

logger = logging.getLogger(__name__)

# A second cheap model with its own daily quota, used when the others fail.
BACKUP_MODEL = "gemini-3.1-flash-lite"


class PipelineResult(BaseModel):
    answer: str
    source_ids: list[str]
    cache_hit: bool
    tier: str | None = None
    model: str | None = None  # None means no answer model was called
    fallback: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float


def open_cache() -> SemanticCache | None:
    """The cache is optional: without it we still answer."""
    try:
        return SemanticCache(connect())
    except (ValueError, redis.RedisError) as error:
        logger.warning("Running without a cache: %s", error)
        return None


def retrieve(query_vector: list[float]) -> list[SearchResult]:
    client = QdrantClient(path=str(QDRANT_DIR))
    try:
        ensure_collection(client)
        return search_collection(client, query_vector)
    finally:
        client.close()


def run_pipeline(question: str) -> PipelineResult:
    if not question.strip():
        raise ValueError("The question is empty.")
    started = time.perf_counter()
    cache = open_cache()
    query_vector = embed_texts([format_query(question)])[0]  # embedded only once

    match = cache.lookup(query_vector) if cache else None
    if match:
        return PipelineResult(
            answer=match.entry.answer,
            source_ids=match.entry.source_ids,
            cache_hit=True,
            latency_seconds=time.perf_counter() - started,
        )

    decision = route(question)
    # The public demo never spends the small strong-model quota.
    model = CHEAP_MODEL if get_demo_settings().demo_mode else decision.model
    sources = retrieve(query_vector)
    # Try each model once, in order; dict.fromkeys drops repeats.
    chain = list(dict.fromkeys([model, CHEAP_MODEL, BACKUP_MODEL]))
    for position, candidate in enumerate(chain):
        try:
            answer = answer_from(question, sources, candidate)
            break
        except (EmbeddingError, ValidationError, ValueError) as error:
            if position == len(chain) - 1:
                raise
            logger.warning("%s failed, trying the next model: %s", candidate, error)
    fallback = position > 0

    source_ids = [result.chunk.chunk_id for result in sources]
    # A refusal may mean search missed; don't keep serving it from the cache.
    if cache and REFUSAL not in answer.text:
        cache.store(
            CacheEntry(
                question=question,
                vector=query_vector,
                answer=answer.text,
                source_ids=source_ids,
            )
        )
    return PipelineResult(
        answer=answer.text,
        source_ids=source_ids,
        cache_hit=False,
        tier=decision.tier,
        model=answer.model,
        fallback=fallback,
        input_tokens=answer.input_tokens,
        output_tokens=answer.output_tokens,
        latency_seconds=time.perf_counter() - started,
    )


def ask(question: str) -> PipelineResult:
    """Answer a question and record it. A logging failure never loses the answer."""
    result = run_pipeline(question)
    try:
        log_request(question, result)
    except (sqlite3.Error, OSError) as error:
        logger.warning("Could not log the request: %s", error)
    return result


def main() -> int:
    try:
        result = ask(" ".join(sys.argv[1:]))
    except (
        EmbeddingError, ValidationError, ValueError, LookupError, RuntimeError, OSError
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"\n{result.answer}\n\nSources: {', '.join(result.source_ids)}")
    print(
        f"Cache: {'HIT' if result.cache_hit else 'MISS'} | Tier: {result.tier or '-'} | "
        f"Model: {result.model or '-'} | Fallback: {'yes' if result.fallback else 'no'}"
    )
    print(
        f"Input tokens: {result.input_tokens} | Output tokens: "
        f"{result.output_tokens} | Latency: {result.latency_seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
