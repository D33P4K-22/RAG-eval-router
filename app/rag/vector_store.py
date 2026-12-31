"""Store and search chunk vectors with Qdrant in local mode."""

import hashlib
import sys

from pydantic import ValidationError
from qdrant_client import QdrantClient, models

from app.config import PROJECT_ROOT
from app.rag.chunker import Chunk
from app.rag.embedder import DIMENSIONS, EmbeddingError, embed_texts, format_query
from app.rag.retriever import TOP_K, SearchResult, load_index

QDRANT_DIR = PROJECT_ROOT / "data" / "qdrant"
COLLECTION = "chunks"


def build_collection(client: QdrantClient) -> int:
    """Rebuild the collection from saved vectors. Returns the number of points."""
    index = load_index()
    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=models.VectorParams(
            size=DIMENSIONS, distance=models.Distance.COSINE
        ),
    )
    points = [
        models.PointStruct(id=number, vector=vector, payload=chunk.model_dump())
        for number, (chunk, vector) in enumerate(index)
    ]
    client.upsert(collection_name=COLLECTION, points=points)
    return client.count(COLLECTION).count


def index_signature(index: list[tuple[Chunk, list[float]]]) -> str:
    """A short fingerprint that changes when any chunk or vector changes."""
    digest = hashlib.sha256()
    for chunk, vector in index:
        digest.update(chunk.model_dump_json().encode("utf-8"))
        digest.update(repr(vector).encode("utf-8"))
    return digest.hexdigest()


def ensure_collection(client: QdrantClient) -> int:
    """Reuse the saved collection; rebuild only if it is missing or out of date."""
    marker = QDRANT_DIR.parent / "qdrant_signature.txt"
    signature = index_signature(load_index())
    if (
        client.collection_exists(COLLECTION)
        and marker.exists()
        and marker.read_text(encoding="utf-8") == signature
    ):
        return client.count(COLLECTION).count
    marker.unlink(missing_ok=True)  # an interrupted rebuild must run again
    count = build_collection(client)
    marker.write_text(signature, encoding="utf-8")
    return count


def search_collection(
    client: QdrantClient, query_vector: list[float], top_k: int = TOP_K
) -> list[SearchResult]:
    """Return the chunks nearest to the query vector, best first."""
    response = client.query_points(
        collection_name=COLLECTION, query=query_vector, limit=top_k
    )
    return [
        SearchResult(chunk=Chunk.model_validate(point.payload), score=point.score)
        for point in response.points
    ]


def main() -> int:
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        print("ERROR: Type a question after the command.", file=sys.stderr)
        return 1
    client: QdrantClient | None = None
    try:
        client = QdrantClient(path=str(QDRANT_DIR))
        print(f"Points in Qdrant: {ensure_collection(client)}")
        query_vector = embed_texts([format_query(question)])[0]
        results = search_collection(client, query_vector)
    except (
        EmbeddingError, ValidationError, ValueError, LookupError, RuntimeError, OSError
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if client is not None:
            client.close()
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        print(f"{rank}. {result.score:.3f} | {chunk.chunk_id} | {chunk.heading}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
