"""Fast tests for the core logic. No API calls, no Redis server, no .env needed."""

from unittest.mock import MagicMock

import pytest
import redis

import app.pipeline as pipeline
from app.cache import CacheEntry, SemanticCache
from app.rag.bm25 import BM25Index, tokenize
from app.rag.chunker import Chunk
from app.rag.generator import REFUSAL, Answer
from app.rag.hybrid import fuse
from app.router import route


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, source="test", heading="Heading", text=text)


def cache_holding(vector: list[float]) -> SemanticCache:
    """A cache with one saved answer, backed by a pretend Redis."""
    entry = CacheEntry(question="q", vector=vector, answer="saved", source_ids=[])
    client = MagicMock()
    client.scan_iter.return_value = ["key"]
    client.mget.return_value = [entry.model_dump_json()]
    return SemanticCache(client)


@pytest.mark.parametrize(
    ("question", "tier"),
    [
        ("How do I create a virtual environment?", "cheap"),
        ("What is the difference between a list and a tuple?", "strong"),
    ],
)
def test_router_picks_tier(question: str, tier: str) -> None:
    assert route(question).tier == tier


def test_router_rejects_empty_question() -> None:
    with pytest.raises(ValueError):
        route("   ")


def test_tokenize_keeps_python_names_whole() -> None:
    assert tokenize("Call __init__ now!") == ["call", "__init__", "now"]


def test_bm25_returns_only_chunks_sharing_a_word() -> None:
    index = BM25Index([make_chunk("a", "lists and loops"), make_chunk("b", "modules")])
    assert [chunk.chunk_id for chunk, _ in index.search("loops")] == ["a"]


def test_fusion_favours_a_chunk_found_by_both_searches() -> None:
    a, b, c = (make_chunk(name, name) for name in "abc")
    assert fuse([a, b], [c, b])[0].chunk.chunk_id == "b"


def test_cache_reuses_only_very_similar_questions() -> None:
    cache = cache_holding([1.0, 0.0])
    assert cache.lookup([1.0, 0.0]) is not None
    assert cache.lookup([0.8, 0.6]) is None  # similarity 0.8 is below 0.95


def test_broken_redis_means_a_miss_not_a_crash() -> None:
    client = MagicMock()
    client.scan_iter.side_effect = redis.ConnectionError("down")
    assert SemanticCache(client).lookup([1.0]) is None


@pytest.mark.parametrize(("text", "stored"), [(REFUSAL, False), ("Use pip [1].", True)])
def test_refusals_are_not_cached(
    monkeypatch: pytest.MonkeyPatch, text: str, stored: bool
) -> None:
    cache = MagicMock()
    cache.lookup.return_value = None
    answer = Answer(
        text=text, sources=[], model="m",
        input_tokens=1, output_tokens=1, latency_seconds=1.0,
    )
    monkeypatch.setattr(pipeline, "open_cache", lambda: cache)
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[1.0]])
    monkeypatch.setattr(pipeline, "retrieve", lambda vector: [])
    monkeypatch.setattr(pipeline, "answer_from", lambda *args: answer)

    pipeline.run_pipeline("hello")

    assert cache.store.called is stored
