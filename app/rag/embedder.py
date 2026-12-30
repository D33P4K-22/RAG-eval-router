"""Turn text into embedding vectors using the Gemini REST API."""

import json
import math
import time
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import BaseModel, Field

from app.config import get_settings

MODEL = "models/gemini-embedding-2"
URL = f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:batchEmbedContents"
DIMENSIONS = 768
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 4


class Embedding(BaseModel):
    values: list[float] = Field(min_length=DIMENSIONS, max_length=DIMENSIONS)


class EmbedResponse(BaseModel):
    embeddings: list[Embedding]


class EmbeddingError(RuntimeError):
    """Raised when we cannot get embeddings from the API."""


def format_document(title: str, text: str) -> str:
    """The layout this model expects for stored documents."""
    return f"title: {title} | text: {text}"


def format_query(question: str) -> str:
    """The layout this model expects for search questions."""
    return f"task: search result | query: {question}"


def post_json(
    payload: dict[str, object],
    url: str = URL,
    timeout: float = TIMEOUT_SECONDS,
    attempts: int = MAX_ATTEMPTS,
) -> bytes:
    """Send one request, retrying failures that may be temporary."""
    request = Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": get_settings().gemini_api_key.get_secret_value(),
        },
        method="POST",
    )
    problem = ""
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            problem = f"HTTP {error.code}: {detail}"
            # Other 4xx errors mean the request is wrong; retrying won't help.
            if error.code != 429 and error.code < 500:
                break
        except (OSError, HTTPException) as error:
            problem = f"Network problem: {error}"
        if attempt < attempts:
            time.sleep(5 * 2 ** (attempt - 1))  # 5, 10, 20 seconds
    raise EmbeddingError(problem)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one vector per text, in the same order."""
    payload: dict[str, object] = {
        "requests": [
            {
                "model": MODEL,
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": DIMENSIONS,
            }
            for text in texts
        ]
    }
    result = EmbedResponse.model_validate_json(post_json(payload))
    if len(result.embeddings) != len(texts):
        raise EmbeddingError("The API returned the wrong number of vectors.")
    return [item.values for item in result.embeddings]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How closely two vectors point the same way (higher means more alike)."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.hypot(*a) * math.hypot(*b))


if __name__ == "__main__":
    query, related, unrelated = embed_texts(
        [
            format_query("How do I install a package?"),
            format_document("pip", "Use pip install to add a library."),
            format_document("food", "Bananas are rich in potassium."),
        ]
    )
    print(f"Dimensions: {len(query)}")
    print(f"Related:   {cosine_similarity(query, related):.3f}")
    print(f"Unrelated: {cosine_similarity(query, unrelated):.3f}")
