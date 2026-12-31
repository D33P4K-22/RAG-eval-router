"""Download the documents that our RAG system answers questions from."""

import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Pinned to one release, so every run gets identical text.
BASE_URL = "https://raw.githubusercontent.com/python/cpython/v3.13.8/Doc/tutorial"
FILE_NAMES: tuple[str, ...] = (
    "introduction.rst",
    "appetite.rst",
    "controlflow.rst",
    "datastructures.rst",
    "modules.rst",
    "inputoutput.rst",
    "errors.rst",
    "classes.rst",
    "venv.rst",
)

TIMEOUT_SECONDS = 20
MAX_ATTEMPTS = 3


def fetch(url: str) -> bytes:
    """Download a URL, retrying failures that may be temporary."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urlopen(url, timeout=TIMEOUT_SECONDS) as response:
                return response.read()
        except HTTPError as error:
            # A 404 won't fix itself; server errors and rate limits might.
            if error.code < 500 and error.code != 429:
                raise
            last_error = error
        except (OSError, HTTPException) as error:
            last_error = error
        if attempt < MAX_ATTEMPTS:
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed after {MAX_ATTEMPTS} attempts: {url}") from last_error


def main() -> int:
    """Download every document and return an exit code (0 means success)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in FILE_NAMES:
        try:
            content = fetch(f"{BASE_URL}/{name}")
        except (OSError, HTTPException, RuntimeError) as error:
            print(f"ERROR downloading {name}: {error}", file=sys.stderr)
            return 1
        # Write to a temporary file first, so a crash can't leave half a document.
        temp_path = RAW_DIR / f"{name}.tmp"
        temp_path.write_bytes(content)
        temp_path.replace(RAW_DIR / name)
        print(f"Saved {name} ({len(content):,} bytes)")
    print(f"Done: {len(FILE_NAMES)} documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())