"""Split reStructuredText documents into heading-aware chunks."""

from pathlib import Path

from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MAX_CHARS = 1500  # very roughly 350-400 tokens of English text
UNDERLINE_CHARS = set("=-~^*+#")


class Chunk(BaseModel):
    """One searchable piece of a document."""

    chunk_id: str
    source: str
    heading: str
    text: str = Field(min_length=1)


def is_underline(line: str) -> bool:
    """True for lines such as ===== or -----."""
    line = line.rstrip()
    return len(line) >= 3 and line[0] in UNDERLINE_CHARS and line == line[0] * len(line)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Cut a document into (heading, body) pairs."""
    lines = text.splitlines()
    sections: list[tuple[str, str]] = []
    heading = ""
    body: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        next_line = lines[i + 1] if i + 1 < len(lines) else ""
        is_heading = (
            line.strip() != ""
            and not line[0].isspace()
            and not is_underline(line)
            and is_underline(next_line)
            and len(next_line.rstrip()) >= len(line.rstrip())
        )
        if is_heading:
            if body and is_underline(body[-1]):
                body.pop()  # drop the line drawn above a title
            sections.append((heading, "\n".join(body)))
            heading, body = line.strip(), []
            i += 2
        else:
            if not line.startswith(".. _"):  # skip internal link labels
                body.append(line)
            i += 1
    sections.append((heading, "\n".join(body)))
    return sections


def pack(pieces: list[str], separator: str, max_chars: int) -> list[str]:
    """Join neighbouring pieces until the next one would exceed the limit."""
    packed: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}{separator}{piece}" if current else piece
        if current and len(candidate) > max_chars:
            packed.append(current)
            current = piece
        else:
            current = candidate
    if current:
        packed.append(current)
    return packed


def chunk_file(path: Path, max_chars: int = MAX_CHARS) -> list[Chunk]:
    """Turn one document into chunks."""
    chunks: list[Chunk] = []
    for heading, body in split_sections(path.read_text(encoding="utf-8")):
        paragraphs: list[str] = []
        for block in body.split("\n\n"):
            if block.strip():
                # A very long paragraph is cut between lines.
                lines = block.strip("\n").splitlines()
                paragraphs.extend(pack(lines, "\n", max_chars))
        for text in pack(paragraphs, "\n\n", max_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"{path.stem}:{len(chunks)}",
                    source=path.name,
                    heading=heading or path.stem,
                    text=text,
                )
            )
    return chunks


def load_chunks(raw_dir: Path = RAW_DIR) -> list[Chunk]:
    """Chunk every downloaded document."""
    paths = sorted(raw_dir.glob("*.rst"))
    if not paths:
        raise FileNotFoundError(
            f"No documents in {raw_dir}. Run scripts/download_docs.py first."
        )
    return [chunk for path in paths for chunk in chunk_file(path)]


if __name__ == "__main__":
    all_chunks = load_chunks()
    print(f"Chunks: {len(all_chunks)}")
    print(f"Largest: {max(len(c.text) for c in all_chunks)} characters")
    print(f"First venv chunk: {next(c.heading for c in all_chunks if c.source == 'venv.rst')}")