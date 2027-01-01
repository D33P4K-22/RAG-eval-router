# RAG Eval Router

A retrieval-augmented question answering system over the official Python tutorial. It cites its sources, caches answers by meaning, routes each question to a cheap or strong model, and measures its own quality.

**Live demo:** https://rag-eval-router.streamlit.app/

## How a question is answered

```mermaid
flowchart LR
    Q[Question] --> E[Embed] --> C{Similar question cached?}
    C -- yes --> A[Answer]
    C -- no --> R[Route] --> S[Retrieve 4 passages] --> G[Generate with citations] --> A
```

Every answered request is logged to SQLite with its model, tokens and latency.

**Stack:** Python 3.13, Gemini API, Qdrant (local mode), Redis, FastAPI, Streamlit, SQLite, Pydantic, pytest.

## Measured results

### Retrieval (30 questions, 188 passages, top 4)

| Method | hit@1 | hit@4 | recall@4 | MRR |
|---|---|---|---|---|
| Vector | 0.80 | 1.00 | 0.96 | 0.89 |
| BM25 | 0.47 | 0.83 | 0.78 | 0.64 |
| Hybrid (RRF) | 0.80 | 1.00 | 0.93 | 0.87 |

Hybrid search did not beat vector search on this set, so the app uses vector search.

### Answer quality (30 questions, cheap model)

| Faithfulness | Relevance | Avg input tokens | Avg output tokens | Avg latency |
|---|---|---|---|---|
| 5.00 / 5 | 5.00 / 5 | 1283 | 79 | 2.45 s |

Scores come from an LLM judge. A sanity check showed it catches a made-up answer and an off-topic one.

### Cheap vs strong model (8 harder questions)

| Model | Faithfulness | Relevance | Avg output tokens | Avg latency |
|---|---|---|---|---|
| gemini-3.5-flash-lite | 5.00 / 5 | 5.00 / 5 | 132 | 8.66 s |
| gemini-3.8-flash | 5.00 / 5 | 5.00 / 5 | 610 | 15.43 s |

The judge could not tell the two apart, while the strong model wrote about 4.6 times as many tokens and took longer. With 8 questions and every score at the maximum, this shows **no measurable gain**, not that the models are equal. The runs were on different days, so treat latency as indicative.

### Unanswerable questions

All 12 questions the documents cannot answer (off-topic, missing topics, a false premise, an instruction to ignore the sources) were refused.

### New, casually worded questions (the hardest test)

20 questions written by a separate AI without seeing the documents, graded row by row (mostly by an AI, partly by me). Correct means supported and complete, or a justified refusal.

**11 of 20 correct.** The main failure is refusing questions the documents can partly answer (6 of 7 refusals judged wrong).

I tried letting the model give partial answers. Refusals fell from 7 to 4, but correct answers stayed at 11 and one unanswerable question no longer got the exact refusal, so I reverted it.

### Cache and latency (scripted traffic)

| | Requests | Median latency | Answer-model tokens |
|---|---|---|---|
| Cache hit | 10 | 1.37 s | 0 |
| Cache miss, before the fix below | 29 | 19.21 s | 39,885 total |

The hits are deliberate repeats, so this says nothing about real-world hit rate. A hit still needs one embedding call.

## A performance problem I found and fixed

Cache misses were far slower than the model alone. Timing the database step showed the Qdrant collection was rebuilt on **every request**, costing 16.29 s. It is now rebuilt only when a fingerprint of the chunks and vectors changes. Three later misses took 3.35 s, 2.71 s and 2.42 s (too few for a new median).

## Design decisions

- **Measure before adopting:** hybrid search was built, benchmarked and left out.
- **Strict cache threshold (0.95):** similar wording can mean something different.
- **Refusals are not cached:** a refusal can be a search miss, and caching would repeat it.
- **Fail safe:** if a model fails, a cheaper or backup model is tried (the backup is not yet evaluated). A broken cache never blocks a request.
- **Protected demo:** the public site uses cheap models only and has a daily question limit.
- **Explainable routing:** simple rules that return the reasons for each decision.

## Known limitations

- The test sets are small, and the questions were written with an AI assistant from the same documents.
- The judge is the same model that writes the cheap answers, which may bias scores.
- It over-refuses casually worded questions (see above), and the easy-set scores overstate quality.
- Known search miss: "How do I pass a dictionary as keyword arguments?" does not retrieve the *Unpacking Argument Lists* passage.
- The strong model (free tier) has at times timed out or been unavailable.
- Judge scores hit the maximum on both sets, so the evaluation is too easy to separate good from better.
- The router misses some hard questions, such as bug-fix requests.
- Local Qdrant allows one client at a time, so the API handles requests one by one.

## Run it

You need a [Gemini API key](https://aistudio.google.com/apikey). Redis is optional. Commands are for Windows.

```
git clone https://github.com/D33P4K-22/RAG-eval-router.git
cd RAG-eval-router
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file (never commit it):

```
GEMINI_API_KEY=your-key
REDIS_URL=rediss://your-redis-url
```

Download the documents and build the index (several minutes, because of free-tier rate limits):

```
python scripts/download_docs.py
python -m app.rag.indexer
```

| Task | Command |
|---|---|
| Ask a question | `python -m app.pipeline "How do I create a virtual environment?"` |
| Dashboard | `python -m streamlit run dashboard.py` |
| API (docs at `/docs`) | `python -m uvicorn app.api.main:app` |
| Tests | `pip install -r requirements-dev.txt` then `python -m pytest tests -q` |
| Retrieval benchmark | `python -m evaluation.retrieval` |
| Answer evaluation | `python -m evaluation.answers baseline` |

## Credits and license

Source text: CPython v3.13.8 tutorial, Python Software Foundation. Code: MIT license.
