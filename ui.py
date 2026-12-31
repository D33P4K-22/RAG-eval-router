"""Look of the dashboard: CSS and static HTML. No data loading happens here."""

from html import escape

import streamlit as st

REPO_URL = "https://github.com/D33P4K-22/RAG-eval-router"

CSS = """
<style>
html { scroll-behavior: smooth; }
header[data-testid="stHeader"] { display: none; }
.block-container { max-width: 1080px; padding-top: 0; padding-bottom: 3rem; }
.anchor { scroll-margin-top: 4rem; }
[data-testid="stLayoutWrapper"]:has(> .st-key-nav) { position: sticky; top: 0;
  z-index: 99; background: #0C111D; border-bottom: 1px solid #25304A; }
[data-testid="stMetricValue"] { font-size: 1.5rem; }
.nav { display: flex; flex-wrap: wrap; gap: 1.4rem; padding: .9rem 0 .4rem; }
.nav a { color: #9AA6BF; text-decoration: none; font-size: .9rem; }
.nav a:hover { color: #F2A93B; }
.nav b { margin-right: auto; color: #E8ECF4; }
.hero { padding: 4.5rem 0 2rem; }
.hero h1 { font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.1; padding: 0; }
.hero h1 span { color: #F2A93B; }
.hero p { color: #9AA6BF; font-size: 1.1rem; max-width: 44rem; }
.cta { display: inline-block; margin: .8rem .6rem 0 0; padding: .6rem 1.2rem;
  border-radius: 8px; border: 1px solid #F2A93B; text-decoration: none;
  color: #F2A93B !important; font-weight: 600; }
.cta.solid { background: #F2A93B; color: #0C111D !important; }
.grid { display: grid; gap: .9rem; margin: 1rem 0;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); }
.card { background: #141B2B; border: 1px solid #25304A; border-radius: 12px;
  padding: 1.1rem; transition: transform .2s, border-color .2s; }
.card:hover { transform: translateY(-3px); border-color: #F2A93B; }
.card .big { font-size: 2rem; font-weight: 700; color: #F2A93B; }
.card h4 { margin: 0 0 .4rem; padding: 0; font-size: 1rem; }
.card p { margin: 0; color: #9AA6BF; font-size: .9rem; }
.eyebrow { color: #F2A93B; font-size: .8rem; letter-spacing: .12em;
  text-transform: uppercase; margin-top: 3.5rem; }
.trace { display: flex; flex-wrap: wrap; gap: .5rem; margin: .5rem 0 1rem; }
.trace span { padding: .3rem .8rem; border-radius: 99px; font-size: .85rem;
  border: 1px solid #25304A; color: #6C7894; }
.trace span.on { border-color: #4FD1A5; color: #4FD1A5; }
.foot { margin-top: 4rem; border-top: 1px solid #25304A; padding-top: 1.2rem;
  color: #9AA6BF; font-size: .85rem; }
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; } .card { transition: none; } }
</style>
"""

STEPS = [
    ("1. Embed", "The question becomes 768 numbers that capture its meaning."),
    ("2. Cache", "A very similar earlier question returns its saved answer."),
    ("3. Route", "Simple rules pick a cheap or a strong model, with reasons."),
    ("4. Retrieve", "Qdrant finds the 4 closest passages in the documents."),
    ("5. Generate", "The model answers from those passages only, with citations."),
    ("6. Log", "Model, tokens and time are recorded for every request."),
]

DECISIONS = [
    ("Measure before adopting", "Hybrid search was built and benchmarked, but "
     "did not beat plain vector search on this set, so it was not adopted."),
    ("Strict cache threshold", "Similar wording can mean something different, "
     "so only very close questions reuse an answer."),
    ("Fail safe", "If the strong model fails, the cheap one answers. A broken "
     "cache never blocks a request."),
    ("Known limitations", "Small test sets, the judge is the same model that "
     "writes cheap answers, and the free strong model can time out."),
]


def cards(items: list[tuple[str, str]]) -> None:
    body = "".join(
        f'<div class="card"><h4>{escape(title)}</h4><p>{escape(text)}</p></div>'
        for title, text in items
    )
    st.html(f'<div class="grid">{body}</div>')


def stats(items: list[tuple[str, str]]) -> None:
    body = "".join(
        f'<div class="card"><div class="big">{escape(value)}</div>'
        f"<p>{escape(label)}</p></div>"
        for value, label in items
    )
    st.html(f'<div class="grid">{body}</div>')


def section(anchor: str, eyebrow: str, title: str) -> None:
    st.html(f'<div class="anchor" id="{anchor}"><div class="eyebrow">{eyebrow}</div></div>')
    st.header(title, anchor=False)


def trace(steps: list[tuple[str, bool]]) -> None:
    """Show which pipeline steps ran for one request."""
    body = "".join(
        f'<span class="{"on" if ran else ""}">{escape(name)}</span>' for name, ran in steps
    )
    st.html(f'<div class="trace">{body}</div>')


def top() -> None:
    st.html(CSS)
    with st.container(key="nav"):
        st.html(
            '<div class="nav"><b>RAG Eval Router</b><a href="#how">How it works</a>'
            '<a href="#demo">Live demo</a><a href="#results">Results</a>'
            '<a href="#engineering">Engineering</a></div>'
        )
    st.html(
        '<div class="hero"><h1>Answers you can check,<br>'
        "<span>at a cost you can see.</span></h1>"
        "<p>A retrieval-augmented question answering system over the official Python "
        "tutorial. It cites its sources, reuses answers it already has, picks a model "
        "for each question, and measures its own quality.</p>"
        '<a class="cta solid" href="#demo">Try the live demo</a>'
        f'<a class="cta" href="{REPO_URL}" target="_blank">View the code</a></div>'
    )


def footer() -> None:
    st.html(
        '<div class="foot">Built with Python, Gemini, Qdrant, Redis, FastAPI and '
        "Streamlit. Source text: CPython v3.13.8 tutorial, Python Software "
        f'Foundation. <a href="{REPO_URL}" target="_blank">GitHub</a></div>'
    )
