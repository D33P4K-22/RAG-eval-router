"""HTTP API in front of the pipeline."""

import logging
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints, ValidationError

from app.pipeline import PipelineResult, ask
from app.rag.embedder import EmbeddingError

logger = logging.getLogger(__name__)
app = FastAPI(title="RAG Eval Router")

# Local-mode Qdrant lets only one client open its folder at a time,
# so requests take turns.
pipeline_lock = Lock()


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)
    ]


@app.get("/health")
def health() -> dict[str, str]:
    """Is the server running? Calls no external service."""
    return {"status": "ok"}


@app.post("/ask")
def ask_question(request: AskRequest) -> PipelineResult:
    try:
        with pipeline_lock:
            return ask(request.question)
    except (EmbeddingError, ValidationError, ValueError) as error:
        logger.exception("The AI service failed")
        raise HTTPException(502, "The AI service failed. Try again later.") from error
    except (LookupError, RuntimeError, OSError) as error:
        logger.exception("The server could not handle the question")
        raise HTTPException(500, "The server could not handle the question.") from error
