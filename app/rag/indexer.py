"""Embed every chunk once and save the vectors to disk."""

import hashlib
import sys
import time
from pathlib import Path

from pydantic import BaseModel, ValidationError

from app.config import PROJECT_ROOT
from app.rag.chunker import Chunk, load_chunks
from app.rag.embedder import (
    DIMENSIONS,
    MODEL,
    EmbeddingError,
    embed_texts,
    format_document,
)

INDEX_PATH = PROJECT_ROOT / "data" / "index" / "vectors.json"
BATCH_SIZE = 20
# Two batches a minute at most keeps us under the request and token limits.
PAUSE_SECONDS = 31


class VectorStore(BaseModel):
    """Saved vectors, looked up by a fingerprint of what was embedded."""

    vectors: dict[str, list[float]] = {}


def document_text(chunk: Chunk) -> str:
    return format_document(chunk.heading, chunk.text)


def fingerprint(text: str) -> str:
    """Changes whenever the text, model or vector size changes."""
    key = f"{MODEL}|{DIMENSIONS}|{text}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def load_store(path: Path = INDEX_PATH) -> VectorStore:
    if not path.exists():
        return VectorStore()
    return VectorStore.model_validate_json(path.read_text(encoding="utf-8"))


def save_store(store: VectorStore, path: Path = INDEX_PATH) -> None:
    """Write to a temporary file first, so a crash can't corrupt the index."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(store.model_dump_json(), encoding="utf-8")
    temp_path.replace(path)


def build_index(chunks: list[Chunk]) -> int:
    """Embed only the chunks that aren't saved yet. Returns how many were new."""
    store = load_store()
    pending: dict[str, str] = {}
    for chunk in chunks:
        text = document_text(chunk)
        key = fingerprint(text)
        if key not in store.vectors:
            pending[key] = text

    items = list(pending.items())
    for start in range(0, len(items), BATCH_SIZE):
        if start:
            time.sleep(PAUSE_SECONDS)
        batch = items[start : start + BATCH_SIZE]
        vectors = embed_texts([text for _, text in batch])
        for (key, _), vector in zip(batch, vectors, strict=True):
            store.vectors[key] = vector
        save_store(store)  # keep progress even if a later batch fails
        print(f"Embedded {start + len(batch)}/{len(items)}", flush=True)
    return len(items)


def main() -> int:
    try:
        chunks = load_chunks()
        new = build_index(chunks)
    except (EmbeddingError, ValidationError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        print("Progress is saved. Run again to continue.", file=sys.stderr)
        return 1
    print(f"Done: {len(chunks)} chunks indexed ({new} newly embedded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())