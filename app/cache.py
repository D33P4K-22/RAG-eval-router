"""A semantic cache: reuse an answer when a new question means the same thing."""

import hashlib
import logging
import sys

import certifi
import redis
from pydantic import BaseModel, ValidationError

from app.config import get_settings
from app.rag.embedder import (
    MODEL,
    EmbeddingError,
    cosine_similarity,
    embed_texts,
    format_query,
)

logger = logging.getLogger(__name__)

# Change the version when the prompt or retrieval changes, to drop old answers.
PREFIX = f"semcache:v1:{MODEL}:"
TTL_SECONDS = 24 * 60 * 60
THRESHOLD = 0.95  # a cautious starting guess, to be tuned with real questions


class CacheEntry(BaseModel):
    question: str
    vector: list[float]
    answer: str
    source_ids: list[str]


class CacheMatch(BaseModel):
    entry: CacheEntry
    similarity: float


class SemanticCache:
    """Cache problems are logged, never allowed to break answering."""

    def __init__(self, client: redis.Redis, prefix: str = PREFIX) -> None:
        self.client = client
        self.prefix = prefix

    def store(self, entry: CacheEntry) -> bool:
        key = self.prefix + hashlib.sha256(entry.question.encode("utf-8")).hexdigest()
        try:
            self.client.set(key, entry.model_dump_json(), ex=TTL_SECONDS)
        except redis.RedisError as error:
            logger.warning("Cache write failed: %s", error)
            return False
        return True

    def closest(self, vector: list[float]) -> CacheMatch | None:
        """Return the most similar cached question, however similar it is."""
        best: CacheMatch | None = None
        try:
            keys = list(self.client.scan_iter(match=f"{self.prefix}*", count=100))
            values = self.client.mget(keys) if keys else []
        except redis.RedisError as error:
            logger.warning("Cache read failed: %s", error)
            return None
        for value in values:
            if value is None:  # expired between the two calls
                continue
            try:
                entry = CacheEntry.model_validate_json(value)
                similarity = cosine_similarity(vector, entry.vector)
            except (ValidationError, ValueError, ZeroDivisionError):
                logger.warning("Skipping a damaged cache entry.")
                continue
            if best is None or similarity > best.similarity:
                best = CacheMatch(entry=entry, similarity=similarity)
        return best

    def lookup(self, vector: list[float]) -> CacheMatch | None:
        """Return a match only if it is similar enough to reuse."""
        match = self.closest(vector)
        return match if match and match.similarity >= THRESHOLD else None


def connect() -> redis.Redis:
    url = get_settings().redis_url
    if url is None:
        raise ValueError("REDIS_URL is missing from .env")
    value = url.get_secret_value()
    options: dict[str, object] = {"socket_timeout": 5, "socket_connect_timeout": 5}
    if value.startswith("rediss://"):
        options["ssl_ca_certs"] = certifi.where()
    return redis.Redis.from_url(value, **options)


def main() -> int:
    """Calibration demo: how similar are reworded and different questions?"""
    original = "How do I create a virtual environment?"
    others = [
        "What is the way to make a venv?",
        "How do I delete a virtual environment?",
    ]
    try:
        client = connect()
        client.ping()
        cache = SemanticCache(client, prefix="semcache:demo:")
        vectors = embed_texts([format_query(q) for q in [original, *others]])
        cache.store(
            CacheEntry(
                question=original, vector=vectors[0], answer="demo", source_ids=[]
            )
        )
        for question, vector in zip(others, vectors[1:], strict=True):
            match = cache.closest(vector)
            if match is None:
                raise ValueError("Nothing was found in the cache.")
            verdict = "HIT" if match.similarity >= THRESHOLD else "MISS"
            print(f"{match.similarity:.3f} {verdict} | {question}")
    except (EmbeddingError, ValueError, redis.RedisError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())