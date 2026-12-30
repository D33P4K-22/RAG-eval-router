"""Log every answered request to SQLite."""

import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel

from app.config import PROJECT_ROOT

DB_PATH = PROJECT_ROOT / "data" / "requests.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    question TEXT NOT NULL,
    cache_hit INTEGER NOT NULL,
    tier TEXT,
    model TEXT,
    fallback INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_seconds REAL NOT NULL
)
"""

COLUMNS = (
    "cache_hit", "tier", "model", "fallback",
    "input_tokens", "output_tokens", "latency_seconds",
)


def log_request(question: str, result: BaseModel, path: Path = DB_PATH) -> None:
    """Save one request. Placeholders (?) block SQL injection."""
    data = result.model_dump()
    names = ("question", *COLUMNS)
    marks = ", ".join("?" for _ in names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as connection, connection:
        connection.execute(SCHEMA)
        connection.execute(
            f"INSERT INTO requests ({', '.join(names)}) VALUES ({marks})",
            (question, *(data[column] for column in COLUMNS)),
        )


def recent(limit: int = 5, path: Path = DB_PATH) -> list[tuple]:
    with closing(sqlite3.connect(path, timeout=5)) as connection:
        return connection.execute(
            "SELECT id, cache_hit, model, input_tokens, output_tokens, "
            "ROUND(latency_seconds, 2) FROM requests ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()


if __name__ == "__main__":
    if DB_PATH.exists():
        print("(id, cache_hit, model, input, output, seconds)")
        for row in recent():
            print(row)
    else:
        print("No requests logged yet.")