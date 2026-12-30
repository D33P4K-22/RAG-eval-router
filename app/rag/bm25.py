"""Keyword search with the BM25 ranking formula."""

import math
import re
import sys
from collections import Counter

from app.rag.chunker import Chunk, load_chunks

K1 = 1.5  # how quickly repeating a word stops adding to the score
B = 0.75  # how strongly long chunks are penalised
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, keeping names such as __init__ in one piece."""
    return TOKEN_PATTERN.findall(text.lower())


class BM25Index:
    """Count words once, then score any question against every chunk."""

    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build an index without chunks.")
        self.chunks = chunks
        self.word_counts = [Counter(tokenize(f"{c.heading} {c.text}")) for c in chunks]
        self.lengths = [sum(counts.values()) for counts in self.word_counts]
        self.average_length = sum(self.lengths) / len(chunks)
        # For each word: in how many chunks does it appear?
        self.chunk_frequency = Counter(
            word for counts in self.word_counts for word in counts
        )

    def idf(self, word: str) -> float:
        """Rare words are worth more than common ones."""
        found_in = self.chunk_frequency[word]
        return math.log(1 + (len(self.chunks) - found_in + 0.5) / (found_in + 0.5))

    def search(self, question: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        """Return up to top_k chunks that share words with the question."""
        words = set(tokenize(question))
        results: list[tuple[Chunk, float]] = []
        for chunk, counts, length in zip(
            self.chunks, self.word_counts, self.lengths, strict=True
        ):
            length_penalty = K1 * (1 - B + B * length / self.average_length)
            score = sum(
                self.idf(word) * counts[word] * (K1 + 1) / (counts[word] + length_penalty)
                for word in words
                if word in counts
            )
            if score > 0:
                results.append((chunk, score))
        results.sort(key=lambda item: item[1], reverse=True)
        return results[:top_k]


def main() -> int:
    question = " ".join(sys.argv[1:])
    if not tokenize(question):
        print("ERROR: Type a question after the command.", file=sys.stderr)
        return 1
    results = BM25Index(load_chunks()).search(question)
    if not results:
        print("No chunk shares a word with that question.")
    for rank, (chunk, score) in enumerate(results, start=1):
        print(f"{rank}. {score:.3f} | {chunk.chunk_id} | {chunk.heading}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
