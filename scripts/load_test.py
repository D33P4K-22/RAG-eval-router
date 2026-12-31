"""Send the test questions through the pipeline to fill the request log.

This is scripted traffic, not real users. The second pass repeats questions on
purpose to measure cache hits, so the hit rate says nothing about real demand.
"""

import argparse
import sys
import time
from statistics import median

from app.pipeline import PipelineResult, ask
from app.rag.embedder import EmbeddingError
from app.router import route
from evaluation.dataset import load_questions

REPEATS = 10
MISS_PAUSE_SECONDS = 5  # stays under 15 model calls a minute
HIT_PAUSE_SECONDS = 1
MAX_FAILURES_IN_A_ROW = 3


def describe(label: str, results: list[PipelineResult]) -> str:
    if not results:
        return f"{label}: none"
    seconds = median(r.latency_seconds for r in results)
    tokens = sum(r.input_tokens + r.output_tokens for r in results)
    return f"{label}: {len(results)} | median {seconds:.2f}s | {tokens} tokens"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="only the first N questions")
    args = parser.parse_args()

    # Strong-model questions are left out to protect its small daily quota.
    questions = [
        q.question
        for q in load_questions()[: args.limit]
        if route(q.question).tier == "cheap"
    ]
    queue = questions + questions[:REPEATS]
    results: list[PipelineResult] = []
    failures = 0
    for number, question in enumerate(queue, start=1):
        try:
            result = ask(question)
        except (EmbeddingError, ValueError, LookupError, RuntimeError, OSError) as error:
            failures += 1
            print(f"{number}/{len(queue)} failed: {str(error)[:100]}", file=sys.stderr)
            if failures == MAX_FAILURES_IN_A_ROW:
                print("Stopping: too many failures in a row.", file=sys.stderr)
                break
            time.sleep(MISS_PAUSE_SECONDS)
            continue
        failures = 0
        results.append(result)
        state = "hit" if result.cache_hit else "miss"
        print(f"{number}/{len(queue)} {state} {result.latency_seconds:.2f}s", flush=True)
        time.sleep(HIT_PAUSE_SECONDS if result.cache_hit else MISS_PAUSE_SECONDS)

    print()
    print(describe("Hits", [r for r in results if r.cache_hit]))
    print(describe("Misses", [r for r in results if not r.cache_hit]))
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
