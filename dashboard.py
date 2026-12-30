"""Read-only dashboard over saved evaluation results and the request log."""

import json
import sqlite3
from contextlib import closing

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from app.tracking import DB_PATH
from evaluation.answers import RESULTS_DIR, Record, Report
from evaluation.retrieval import RESULTS_PATH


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
    st.header("Retrieval benchmark")
    if not RESULTS_PATH.exists():
        st.info("No retrieval results yet.")
        return
    summary = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))["summary"]
    table = pd.DataFrame(summary).T
    st.dataframe(table.style.format("{:.2f}"))
    st.bar_chart(table, stack=False)


def show_answers() -> None:
    st.header("Answer quality (LLM judge, 1 to 5)")
    easy = load_records("answers_baseline")
    if easy:
        st.subheader("Easy set, cheap model")
        st.dataframe(pd.DataFrame({"cheap": summarise(list(easy.values()))}).T)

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
    st.header("Request log")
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
    st.dataframe(log, hide_index=True)


st.set_page_config(page_title="RAG Eval Router", layout="wide")
st.title("RAG Evaluation and Cost-Routing Dashboard")
for section in (show_retrieval, show_answers, show_requests):
    try:
        section()
    except (ValidationError, ValueError, KeyError, sqlite3.Error, OSError) as error:
        st.error(f"Could not load this section: {error}")
