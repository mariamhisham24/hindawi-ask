"""
Hindawi Ask — Streamlit UI (Lab Task 4).

Two run modes, same UI and same RAG engine:

1. Endpoint mode (the Lab Task 4 setup): set API_URL to the FastAPI
   backend exposed through ngrok. The UI contains no answering logic;
   every question is sent over HTTP to the endpoint and the returned
   answer, confidence, cited sources and follow-ups are rendered here.
2. Embedded mode (Streamlit Community Cloud): with no API_URL set, the
   RAG engine runs in-process, because Community Cloud hosts a single
   Streamlit process. This keeps the public demo alive without a laptop
   or an ngrok tunnel, while endpoint mode remains the lab architecture.

Extras beyond a plain chat box:
- upload any PDF and ask questions about it (new knowledge base),
- retrieval-mode ablation switch (hybrid vs word-only vs char-only),
- analytics tab (index stats, section sizes, session metrics),
- benchmark tab that runs the evaluation suite through the API,
- source excerpts with matched terms highlighted,
- answer feedback + downloadable chat transcript.

Run:
    $env:API_URL="https://<your-ngrok-url>"   (PowerShell)
    streamlit run streamlit_app.py
"""

import html
import os
import re
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Endpoint mode when API_URL is set (lab setup: FastAPI behind ngrok);
# embedded mode otherwise (Streamlit Community Cloud demo).
API_URL = os.getenv("API_URL", "").rstrip("/")
EMBEDDED = not API_URL
BASE_DIR = Path(__file__).parent
DEFAULT_PDF = BASE_DIR / "data" / "Tips Hindawi University Info.pdf"

SUGGESTED = [
    "Where is Tips Hindawi University located?",
    "Does the university offer online programs?",
    "Is there financial aid for international students?",
    "What languages are used for instruction?",
    "How much is the tuition?",
    "إيه المنح المتاحة؟",
]

st.set_page_config(page_title="Hindawi Ask", page_icon="🎓", layout="wide")
st.markdown(
    """
    <style>
      .block-container {max-width: 1080px; padding-top: 1.6rem;}
      .hero {background: linear-gradient(120deg,#0b2440,#14507c 60%,#1b7f8e);
             color:white; border-radius:20px; padding:28px 32px; margin-bottom:16px;
             box-shadow:0 10px 30px rgba(11,36,64,.25);}
      .hero h1 {margin:0; font-size:2.15rem; letter-spacing:.2px;}
      .hero p {margin:.45rem 0 0; opacity:.9; max-width:760px;}
      .badge {display:inline-block; background:rgba(255,255,255,.16);
              border:1px solid rgba(255,255,255,.35); border-radius:999px;
              padding:2px 12px; margin:12px 6px 0 0; font-size:.8rem;}
      mark {background:#ffe58a; padding:0 2px; border-radius:3px;}
    </style>
    <div class="hero">
      <h1>🎓 Hindawi Ask</h1>
      <p>Ask anything about Tips Hindawi University — or upload your own PDF.
         Every answer is grounded in the document and returned with page
         citations, a confidence score, and the exact sources used.</p>
      <span class="badge">Lab Task 4</span>
      <span class="badge">Streamlit UI → ngrok → FastAPI RAG endpoint</span>
      <span class="badge">English + Arabic questions</span>
    </div>
    """,
    unsafe_allow_html=True,
)

for key, default in [
    ("history", []),
    ("document_id", "default"),
    ("document_name", "Tips Hindawi University Info.pdf"),
    ("feedback", {}),
    ("embedded_documents", {}),
]:
    st.session_state.setdefault(key, default)


@st.cache_resource(show_spinner=False)
def _default_engine():
    from rag_engine import HindawiAsk

    return HindawiAsk(DEFAULT_PDF)


def _embedded_engine(document_id: str):
    if document_id == "default":
        return _default_engine()
    return st.session_state.embedded_documents[document_id]


def _embedded_benchmark() -> dict:
    from evaluate import CASES

    engine = _default_engine()
    rows = []
    for case in CASES:
        result = engine.ask(case["question"])
        haystack = result.answer + " " + " ".join(
            source["excerpt"] for source in result.sources
        )
        rows.append(
            {
                "question": case["question"],
                "passed": any(
                    term.lower() in haystack.lower()
                    for term in case["expect_any"]
                ),
                "grounded": result.grounded,
                "confidence": result.confidence,
                "latency_ms": result.latency_ms,
            }
        )
    return {
        "passed": sum(row["passed"] for row in rows),
        "total": len(rows),
        "cases": rows,
    }


def api_get(path: str, **params) -> dict | None:
    if EMBEDDED:
        try:
            if path == "/stats":
                document_id = params.get("document_id", "default")
                return {
                    "document_id": document_id,
                    **_embedded_engine(document_id).stats(),
                }
            if path == "/benchmark":
                return _embedded_benchmark()
        except Exception:
            return None
        return None
    try:
        response = requests.get(
            f"{API_URL}{path}",
            params=params,
            headers={"ngrok-skip-browser-warning": "1"},
            timeout=15,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def ask_api(question: str, top_k: int, mode: str) -> dict:
    if EMBEDDED:
        engine = _embedded_engine(st.session_state.document_id)
        return asdict(engine.ask(question, top_k=top_k, mode=mode))
    response = requests.post(
        f"{API_URL}/ask",
        json={
            "question": question,
            "top_k": top_k,
            "document_id": st.session_state.document_id,
            "mode": mode,
        },
        headers={"ngrok-skip-browser-warning": "1"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def upload_pdf(name: str, content: bytes) -> dict:
    """Index an uploaded PDF in whichever mode the app is running."""
    if EMBEDDED:
        from rag_engine import HindawiAsk

        if not content.startswith(b"%PDF"):
            raise ValueError("File is not a valid PDF.")
        document_id = uuid.uuid4().hex[:8]
        with tempfile.NamedTemporaryFile(
            suffix=".pdf", delete=False
        ) as handle:
            handle.write(content)
            temp_path = Path(handle.name)
        engine = HindawiAsk(temp_path)
        if not engine.chunks:
            raise ValueError("No readable text sections found in this PDF.")
        st.session_state.embedded_documents[document_id] = engine
        return {"document_id": document_id, **engine.stats()}
    response = requests.post(
        f"{API_URL}/documents",
        files={"file": (name, content, "application/pdf")},
        headers={"ngrok-skip-browser-warning": "1"},
        timeout=60,
    )
    response.raise_for_status()
    return response.json()


def highlight(excerpt: str, question: str) -> str:
    text = html.escape(excerpt)
    terms = {
        w for w in re.findall(r"[A-Za-z]{4,}", question.lower())
    }
    for term in sorted(terms, key=len, reverse=True):
        text = re.sub(
            rf"\b({term}\w*)", r"<mark>\1</mark>", text, flags=re.IGNORECASE
        )
    return text


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Knowledge base")
    stats = api_get("/stats", document_id=st.session_state.document_id)
    if stats:
        st.success(
            "Embedded demo mode" if EMBEDDED else "Endpoint connected"
        )
        st.caption(f"📄 {st.session_state.document_name}")
        col1, col2 = st.columns(2)
        col1.metric("Pages", stats["pages"])
        col2.metric("Chunks", stats["chunks"])
        st.metric("Vocabulary", f"{stats['vocabulary']:,}")
    else:
        st.error("Endpoint not reachable")
        st.caption(
            "Start the backend (`uvicorn main:app --port 8000`), expose it "
            "with `ngrok http 8000`, then set API_URL to the ngrok URL."
        )
    st.caption(
        "RAG engine running in-process (Streamlit Cloud)"
        if EMBEDDED
        else f"API_URL: `{API_URL}`"
    )

    uploaded = st.file_uploader("Upload your own PDF to ask about it", type=["pdf"])
    if uploaded is not None and st.button("Index this PDF", use_container_width=True):
        with st.spinner("Indexing document…"):
            try:
                data = upload_pdf(uploaded.name, uploaded.getvalue())
                st.session_state.document_id = data["document_id"]
                st.session_state.document_name = uploaded.name
                st.session_state.history = []
                st.success(
                    f"Indexed {data['pages']} pages into {data['chunks']} chunks. "
                    "Ask away!"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Upload failed: {exc}")
    if st.session_state.document_id != "default" and st.button(
        "Back to university document", use_container_width=True
    ):
        st.session_state.document_id = "default"
        st.session_state.document_name = "Tips Hindawi University Info.pdf"
        st.session_state.history = []
        st.rerun()

    st.divider()
    st.header("Retrieval")
    mode_label = st.radio(
        "Mode (ablation study)",
        ["Hybrid (word + char)", "Word TF-IDF only", "Character TF-IDF only"],
        help="Switch modes and ask the same question with a typo to see "
        "why the hybrid retriever wins.",
    )
    mode = {"Hybrid (word + char)": "hybrid", "Word TF-IDF only": "word"}.get(
        mode_label, "char"
    )
    top_k = st.slider("Retrieved sources (top-k)", 1, 6, 3)

    if st.session_state.history:
        st.divider()
        transcript = "\n\n".join(
            f"**Q:** {t['question']}\n\n**A:** {t['answer']}"
            for t in st.session_state.history
        )
        st.download_button(
            "Download chat transcript (.md)",
            transcript,
            file_name="hindawi_ask_transcript.md",
            use_container_width=True,
        )

chat_tab, analytics_tab, benchmark_tab, how_tab = st.tabs(
    ["💬 Ask", "📊 Analytics", "🧪 Benchmark", "🧭 How it works"]
)

# ------------------------------------------------------------------- chat
with chat_tab:
    st.write("**Try one of the lab questions:**")
    columns = st.columns(3)
    for index, question in enumerate(SUGGESTED):
        if columns[index % 3].button(question, use_container_width=True):
            st.session_state.pending = question

    for turn_index, turn in enumerate(st.session_state.history):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            st.caption(
                f"Confidence {turn['confidence']:.0%} · "
                f"{turn['latency_ms']:.0f} ms · "
                + (
                    "grounded in the document"
                    if turn["grounded"]
                    else "not found in the document — no guessing"
                )
            )
            if turn["sources"]:
                with st.expander("Sources used (matched terms highlighted)"):
                    for source in turn["sources"]:
                        st.markdown(
                            f"**Page {source['page']} · §{source['title']}** "
                            f"(similarity {source['score']:.3f})"
                        )
                        st.progress(min(1.0, source["score"]))
                        st.markdown(
                            highlight(source["excerpt"], turn["question"]),
                            unsafe_allow_html=True,
                        )
                        st.divider()
            fb_col1, fb_col2, _ = st.columns([1, 1, 6])
            if fb_col1.button("👍", key=f"up_{turn_index}"):
                st.session_state.feedback[turn_index] = "helpful"
            if fb_col2.button("👎", key=f"down_{turn_index}"):
                st.session_state.feedback[turn_index] = "not helpful"
            if turn_index in st.session_state.feedback:
                st.caption(f"Feedback: {st.session_state.feedback[turn_index]}")

    if st.session_state.history and st.session_state.history[-1].get("followups"):
        st.write("**Follow-up ideas:**")
        follow_cols = st.columns(3)
        for index, followup in enumerate(
            st.session_state.history[-1]["followups"]
        ):
            if follow_cols[index % 3].button(
                followup, key=f"follow_{index}", use_container_width=True
            ):
                st.session_state.pending = followup

    prompt = st.chat_input("Ask about admissions, tuition, scholarships, housing…")
    question = prompt or st.session_state.pop("pending", None)
    if question:
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the document for a grounded answer…"):
                try:
                    result = ask_api(question, top_k, mode)
                except Exception as exc:
                    st.error(
                        "Could not get an answer. In endpoint mode, check "
                        "that uvicorn and ngrok are running and API_URL "
                        f"is current.\n\n{exc}"
                    )
                else:
                    st.session_state.history.append(result)
                    st.rerun()

# -------------------------------------------------------------- analytics
with analytics_tab:
    if stats:
        st.subheader(f"Index: {st.session_state.document_name}")
        details = pd.DataFrame(stats["chunk_details"])
        st.bar_chart(details.set_index("title")["characters"])
        st.caption("Characters per indexed section — section-aware chunking "
                   "keeps each topic coherent and citable.")
        st.dataframe(details, use_container_width=True, hide_index=True)
    history = st.session_state.history
    st.subheader("This session")
    if history:
        col1, col2, col3 = st.columns(3)
        col1.metric("Questions asked", len(history))
        col2.metric(
            "Average confidence",
            f"{sum(t['confidence'] for t in history) / len(history):.0%}",
        )
        col3.metric(
            "Average latency",
            f"{sum(t['latency_ms'] for t in history) / len(history):.0f} ms",
        )
        session_df = pd.DataFrame(
            [
                {
                    "question": t["question"][:45],
                    "confidence": t["confidence"],
                    "latency_ms": t["latency_ms"],
                }
                for t in history
            ]
        )
        st.bar_chart(session_df.set_index("question")["confidence"])
    else:
        st.info("Ask a few questions in the Ask tab and session analytics "
                "will appear here.")

# -------------------------------------------------------------- benchmark
with benchmark_tab:
    st.write(
        "Runs the evaluation suite: the four Lab Task 2 "
        "questions, tuition, housing, an Arabic question, and a "
        "hallucination probe that must be refused."
    )
    if st.button("Run benchmark", type="primary"):
        with st.spinner("Running the benchmark…"):
            data = api_get("/benchmark")
        if data:
            st.metric("Passed", f"{data['passed']}/{data['total']}")
            st.dataframe(
                pd.DataFrame(data["cases"]),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.error("Benchmark could not run.")

# ------------------------------------------------------------ how it works
with how_tab:
    st.markdown(
        """
        ### Architecture
        ```
        User → Streamlit UI → ngrok public URL → FastAPI endpoint → RAG engine → PDF
                     ↑                                                    │
                     └──────── answer + citations + sources ──────────────┘
        ```
        The UI contains **no answering logic**. Every question travels over
        HTTP to the endpoint, exactly as Lab Task 4 required.

        ### Inside the RAG engine
        1. **Load** — PyMuPDF extracts text page by page, keeping page
           numbers for citations.
        2. **Chunk** — text is grouped under numbered section headings
           (e.g. `4.4 Scholarships`), so each chunk is one coherent topic.
        3. **Retrieve** — hybrid TF-IDF: word n-grams (1–2) for terminology,
           character n-grams (3–5) for typos, English synonym expansion,
           and an Arabic→English keyword map. Use the sidebar ablation
           switch to compare modes live.
        4. **Answer** — sentences are ranked from the retrieved chunks only
           and returned with `[Page X, §Section]` citations. Low-confidence
           questions get an explicit "not in the document" instead of a
           hallucinated answer; absence questions (online programmes) are
           checked against the full text.
        5. **Optional LLM polish** — with `GEMINI_API_KEY` set, Gemini only
           rephrases the grounded facts; the demo never depends on it.

        ### Next steps
        Dense embeddings (sentence-transformers) + FAISS/Chroma behind the
        same API, multi-document citations, and feedback-driven evaluation.
        """
    )
