"""Product page with a live demo, evaluation results and the request log."""

import csv
import json
import logging
import os
import sqlite3
from collections.abc import Callable
from contextlib import closing
from threading import Lock

import pandas as pd
import streamlit as st
from pydantic import TypeAdapter, ValidationError

import ui
from app.demo import get_demo_settings, within_daily_limit
from app.pipeline import PipelineResult, ask
from app.rag.chunker import Chunk, load_chunks
from app.rag.embedder import EmbeddingError
from app.router import route
from app.tracking import DB_PATH
from evaluation.answers import RESULTS_DIR, Record, Report
from evaluation.retrieval import RESULTS_PATH
from evaluation.robustness import RESULTS_PATH as ROBUSTNESS_PATH
from evaluation.robustness import Result

# Streamlit Cloud keeps keys in "secrets"; our code reads environment variables.
try:
    for name, value in st.secrets.items():
        os.environ.setdefault(name, str(value))
except FileNotFoundError:
    pass  # running locally, where .env is used instead

MAX_QUESTIONS = 10  # per browser session, to protect the API quota


@st.cache_resource
def pipeline_lock() -> Lock:
    """One lock shared by all visitors: local Qdrant allows one client at a time."""
    return Lock()


EXAMPLES = [
    "How do I create a virtual environment?",
    "What is the difference between a list and a tuple?",
    "Why does a default list argument keep its values between calls?",
]


def use_example(text: str) -> None:
    st.session_state["question"] = text


def show_answer(result: PipelineResult) -> None:
    miss = not result.cache_hit
    ui.trace(
        [
            ("Embed", True),
            ("Cache hit" if result.cache_hit else "Cache miss", True),
            (f"Route: {result.tier}" if result.tier else "Route skipped", miss),
            ("Retrieve", miss),
            ("Generate", miss),
        ]
    )
    with st.container(border=True):
        st.markdown(result.answer)
    model, tokens_in, tokens_out, seconds = st.columns([2, 1, 1, 1])
    model.metric("Model", result.model or "none (cache)")
    tokens_in.metric("Input tokens", result.input_tokens)
    tokens_out.metric("Output tokens", result.output_tokens)
    seconds.metric("Seconds", f"{result.latency_seconds:.2f}")
    if result.tier == "strong" and get_demo_settings().demo_mode:
        st.caption("The router chose the strong tier. This public demo answers "
                   "with the cheap model to protect its free quota.")
    if result.fallback:
        st.warning("The first-choice model failed, so a backup model answered.")
    chunks = chunk_lookup()
    for number, chunk_id in enumerate(result.source_ids, start=1):
        chunk = chunks.get(chunk_id)
        with st.expander(f"[{number}] {chunk.heading if chunk else chunk_id}"):
            st.text(chunk.text if chunk else "Source text not available.")


def show_ask() -> None:
    ui.section("demo", "Live demo", "Ask the Python tutorial")
    st.caption("Pick an example or write your own, then press Ask.")
    for column, text in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
        column.button(text, on_click=use_example, args=(text,), width="stretch")

    used = st.session_state.get("used", 0)
    question = st.text_input("Your question", key="question", max_chars=500).strip()
    if question:  # the router is plain rules, so this preview costs nothing
        decision = route(question)
        st.caption(
            f"Router preview: **{decision.tier}** model "
            f"({'; '.join(decision.reasons)})"
        )
    submitted = st.button("Ask", type="primary", disabled=used >= MAX_QUESTIONS)
    counter = st.empty()
    counter.caption(f"{used} of {MAX_QUESTIONS} questions used in this session.")

    if submitted and question and used < MAX_QUESTIONS:
        st.session_state["used"] = used + 1
        counter.caption(f"{used + 1} of {MAX_QUESTIONS} questions used in this session.")
        st.session_state.pop("result", None)
        if not within_daily_limit():
            st.warning("The public demo can't take more questions right now. "
                       "Please try again tomorrow.")
            return
        try:
            with st.spinner("Searching the documents..."), pipeline_lock():
                st.session_state["result"] = (question, ask(question))
        except (EmbeddingError, LookupError, RuntimeError, OSError, ValueError):
            logging.exception("Could not answer the question")
            st.error("Could not answer that right now. Please try again later.")
            return
        st.rerun()  # redraw so the counter is up to date

    if "result" in st.session_state:
        asked, result = st.session_state["result"]
        st.subheader("Answer", anchor=False)
        st.text(asked)
        show_answer(result)


def chunk_lookup() -> dict[str, Chunk]:
    try:
        return {chunk.chunk_id: chunk for chunk in load_chunks()}
    except (LookupError, OSError, ValueError):
        return {}


def load_records(name: str) -> dict[str, Record]:
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return {}
    report = Report.model_validate_json(path.read_text(encoding="utf-8"))
    return {record.id: record for record in report.records}


def summarise(records: list[Record]) -> dict[str, float]:
    count = len(records)
    return {
        "answers": count,
        "faithfulness": sum(r.verdict.faithfulness for r in records) / count,
        "relevance": sum(r.verdict.relevance for r in records) / count,
        "input tokens": sum(r.input_tokens for r in records) / count,
        "output tokens": sum(r.output_tokens for r in records) / count,
        "seconds": sum(r.latency_seconds for r in records) / count,
    }


def show_retrieval() -> None:
    st.caption("Share of test questions where search found the right passage. Higher is better.")
    if not RESULTS_PATH.exists():
        st.info("No retrieval results yet.")
        return
    summary = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["summary"]
    table = pd.DataFrame(summary).T
    st.dataframe(table.style.format("{:.2f}"))
    st.bar_chart(table.T, stack=False, color=["#F2A93B", "#4FD1A5", "#7C9CF5"][: len(table)])


def graded_score() -> tuple[int, int] | None:
    """Correct and total answers in the graded sheet of new questions."""
    path = RESULTS_DIR / "hand_grading.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    correct = 0
    for row in rows:
        refused = row["refused"].strip().lower() == "yes"
        needed = ["refusal_right"] if refused else ["supported", "complete"]
        correct += all(row[name].strip().lower() == "y" for name in needed)
    return correct, len(rows)


def show_answers() -> None:
    st.caption("Scored 1 to 5 by an LLM judge.")
    easy = load_records("answers_baseline")
    if easy:
        st.subheader("Easy set, cheap model")
        st.dataframe(pd.DataFrame({"cheap": summarise(list(easy.values()))}).T)

    score = graded_score()
    if score:
        st.subheader("New questions, graded row by row")
        st.markdown(
            f"**{score[0]} of {score[1]} correct.** Questions written by a separate "
            "AI without seeing the documents; graded mostly by an AI, partly by me. "
            "Correct means supported and complete, or a justified refusal."
        )

    cheap = load_records("answers_hard_baseline")
    strong = load_records("answers_hard_strong")
    shared = sorted(cheap.keys() & strong.keys())
    st.subheader("Hard set, cheap vs strong")
    if not shared:
        st.info("No questions have been answered by both models yet.")
        return
    if len(shared) < len(cheap):
        st.warning(
            f"Partial: only {len(shared)} of {len(cheap)} questions have both "
            "answers. Too few to draw a conclusion."
        )
    st.dataframe(
        pd.DataFrame(
            {
                "cheap": summarise([cheap[i] for i in shared]),
                "strong": summarise([strong[i] for i in shared]),
            }
        ).T
    )


def show_requests() -> None:
    st.caption("Totals for this machine. Question text is never shown.")
    if not DB_PATH.exists():
        st.info("No requests logged on this machine.")
        return
    with closing(sqlite3.connect(DB_PATH, timeout=5)) as connection:
        log = pd.read_sql_query("SELECT * FROM requests ORDER BY id DESC", connection)
    if log.empty:
        st.info("No requests logged yet.")
        return
    hits = log["cache_hit"] == 1
    total, rate, hit_time, miss_time = st.columns(4)
    total.metric("Requests", len(log))
    rate.metric("Cache hit rate", f"{hits.mean():.0%}")
    hit_time.metric(
        "Avg seconds, hit",
        f"{log.loc[hits, 'latency_seconds'].mean():.2f}" if hits.any() else "-",
    )
    miss_time.metric(
        "Avg seconds, miss",
        f"{log.loc[~hits, 'latency_seconds'].mean():.2f}" if (~hits).any() else "-",
    )
    st.dataframe(log.drop(columns=["question"]).head(20), hide_index=True)


def headline_stats() -> list[tuple[str, str]]:
    """Numbers for the top of the page, all read from real files."""
    items: list[tuple[str, str]] = []
    chunks = chunk_lookup()
    if chunks:
        items.append((str(len(chunks)), "searchable passages"))
    if RESULTS_PATH.exists():
        results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
        vector = results["summary"]["vector"]
        items.append((f"{vector['hit_at_1']:.0%}", "of easy test questions had a right passage ranked first"))
    easy = load_records("answers_baseline")
    if easy:
        score = summarise(list(easy.values()))["faithfulness"]
        items.append((f"{score:.2f}/5", f"faithfulness on {len(easy)} easy questions, judged by the same model"))
    if ROBUSTNESS_PATH.exists():
        results = TypeAdapter(list[Result]).validate_json(
            ROBUSTNESS_PATH.read_text(encoding="utf-8")
        )
        refused = sum(r.refused for r in results)
        items.append((f"{refused}/{len(results)}", "unanswerable questions refused, not made up"))
    score = graded_score()
    if score:
        items.append((f"{score[0]}/{score[1]}", "new, casually worded questions answered correctly"))
    return items


def safely(part: Callable[[], None]) -> None:
    try:
        part()
    except (ValidationError, ValueError, KeyError, sqlite3.Error, OSError) as error:
        logging.exception("A section failed to load")
        st.error(f"Could not load this section ({type(error).__name__}).")


st.set_page_config(page_title="RAG Eval Router", page_icon="🔎", layout="wide")
ui.top()
safely(lambda: ui.stats(headline_stats()))

ui.section("how", "Pipeline", "How a question is answered")
ui.cards(ui.STEPS)

safely(show_ask)

ui.section("results", "Evidence", "Measured results")
tabs = st.tabs(["Search quality", "Answer quality", "Request log"])
for tab, part in zip(tabs, (show_retrieval, show_answers, show_requests), strict=True):
    with tab:
        safely(part)

ui.section("engineering", "Trade-offs", "Engineering decisions")
ui.cards(ui.DECISIONS)
ui.footer()
