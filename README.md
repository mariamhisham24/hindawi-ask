# 🎓 Hindawi Ask — Lab Task 4

**A grounded RAG assistant with a Streamlit UI, a FastAPI endpoint exposed
through ngrok, page-level citations, and a built-in evaluation benchmark.**

Lab Task 4 asked us to take one of the previous labs and turn it from a
notebook into an application: a user interface connected to an endpoint
through ngrok, where the UI sends the input and displays the result. I chose
**Lab Task 2 (Simple RAG System)** and rebuilt it as **Hindawi Ask** — a chat
assistant that answers questions about Tips Hindawi University strictly from
the official university document. Every answer comes back with citations, a
confidence score, the retrieved sources, and follow-up suggestions. If the
document does not contain the answer, the system says so instead of guessing.

> **Live demo:** deployed on Streamlit Community Cloud (link added after
> deployment). The cloud demo runs the same UI and RAG engine in embedded
> mode; the lab architecture below — Streamlit → ngrok → FastAPI — is how it
> runs locally and how it was presented.

---

## ✨ Features

- **Grounded answers with citations** — every fact is extracted from the
  document and cited as `[Page X, §Section]`.
- **Hybrid retrieval** — word TF-IDF (1–2 grams) for exact terminology plus
  character TF-IDF (3–5 grams) so typos still match
  (*"What scholorships are availble?"* still finds §4.4 Scholarships).
- **Bilingual questions** — ask in English or Arabic
  (e.g. «إيه المنح المتاحة؟»); Arabic keywords are mapped to the English
  document vocabulary.
- **Hallucination guard** — a fuzzy term-coverage check refuses questions
  whose topic is absent from the document (try asking about a football
  team), and absence questions (online programmes) are verified against the
  full text.
- **Upload any PDF** — index a new document from the sidebar and ask
  questions about it immediately, then switch back.
- **Retrieval ablation switch** — compare hybrid vs. word-only vs.
  character-only retrieval live from the sidebar.
- **Analytics tab** — section sizes, index table, session confidence and
  latency metrics.
- **Benchmark tab** — runs the 8-case evaluation suite (the four Lab Task 2
  questions, tuition, housing, an Arabic question, and a hallucination
  probe) and reports pass/fail per case. Current result: **8/8 passed**.
- **Highlighted sources**, follow-up question suggestions, 👍/👎 feedback,
  and a downloadable chat transcript.
- **Optional LLM polish** — with `GEMINI_API_KEY` set, Gemini only rephrases
  the grounded facts; without a key the extractive answer is used, so the
  demo never depends on an external API.

## 🏗️ Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit chat UI<br/>streamlit_app.py]
    UI -->|POST /ask| NG[ngrok public URL]
    NG --> API[FastAPI backend<br/>main.py]
    API --> ENG[RAG engine<br/>rag_engine.py]
    ENG --> PDF[(Tips Hindawi<br/>University Info.pdf)]
    ENG -->|answer + citations + sources| API
    API --> UI
```

In **endpoint mode** (the lab setup) the UI contains no answering logic:
every question travels over HTTP through the ngrok URL to the FastAPI
endpoint, exactly as the task required. In **embedded mode** (Streamlit
Community Cloud, which hosts a single process) the same UI imports the same
RAG engine in-process when no `API_URL` is configured, so the public demo
stays online without a laptop or tunnel.

## 🔍 How the RAG engine works

1. **Load** — PyMuPDF extracts the PDF text page by page, keeping page
   numbers for citations.
2. **Chunk** — text is grouped under its numbered section headings
   (e.g. `4.4 Scholarships`), so each chunk is one coherent, citable topic.
   The default document indexes as **4 pages, 18 chunks, 656 vocabulary
   terms**.
3. **Retrieve** — hybrid scoring
   (`0.6 × word TF-IDF + 0.4 × character TF-IDF`), English synonym
   expansion, and an Arabic→English keyword map.
4. **Answer** — sentences are ranked from the retrieved chunks only and
   returned with citations, a confidence score, and latency. Low-confidence
   or off-topic questions get an explicit *"not in the document"* response.
5. **Evaluate** — `evaluate.py` checks expected evidence per question,
   including absence/hallucination probes; `test_rag.py` holds smoke tests.

## 🚀 Run it locally (endpoint mode, as presented)

```powershell
git clone https://github.com/mariamhisham24/hindawi-ask.git
cd hindawi-ask
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

One command starts the backend and the UI:

```powershell
python run_all.py             # backend :8000 + UI :8501
python run_all.py --ngrok     # also opens a public ngrok endpoint
                              # (needs NGROK_AUTHTOKEN set + pyngrok)
```

Or run the three pieces manually — backend, tunnel, UI pointed at the
tunnel:

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000     # terminal 1
ngrok http 8000                                  # terminal 2
$env:API_URL="https://<your-ngrok-url>"          # terminal 3 (PowerShell)
streamlit run streamlit_app.py
```

`connect_ngrok.py` is a helper that reads an ngrok authtoken from the
clipboard (never printed), opens a tunnel to the running backend, and
starts a second UI whose `API_URL` is the public ngrok URL — handy for
proving in a live demo that the UI really talks to the endpoint.

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with
   GitHub, and choose **Create app → Deploy a public app from GitHub**.
3. Select this repository, branch `main`, main file `streamlit_app.py`.
4. Deploy. No secrets are required: with no `API_URL` secret set, the app
   runs in embedded mode. (Setting an `API_URL` secret pointing at a hosted
   FastAPI backend switches it back to endpoint mode.)

## 🔌 API reference

Interactive Swagger docs are served at `<endpoint>/docs`.

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Service status and indexed-document count |
| `GET` | `/stats?document_id=default` | Pages, chunks, vocabulary, section details |
| `POST` | `/documents` | Upload a PDF (≤ 10 MB) and index it as a new knowledge base |
| `POST` | `/ask` | `{question, top_k, document_id, mode}` → answer, grounded flag, confidence, latency, cited sources, follow-ups |
| `GET` | `/benchmark` | Runs the 8-case evaluation suite and returns pass/fail per case |

```bash
curl -X POST <endpoint>/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Is there financial aid for international students?", "top_k": 3}'
```

## 🧪 Evaluate

```powershell
python evaluate.py     # 8-case benchmark incl. hallucination probes
python -m pytest -q    # smoke tests (pip install pytest)
```

## 📈 What improved over Lab Task 2

| Lab Task 2 | Lab Task 4 (Hindawi Ask) |
|---|---|
| Notebook cells, printed answers | Chat UI + HTTP API anyone can call |
| Word TF-IDF only | Hybrid word + character TF-IDF (typo-tolerant) |
| English questions only | English + Arabic questions |
| Answer text only | Answer + confidence + latency + cited, highlighted sources |
| Hard-coded handling of the 4 lab questions | Generic grounded answering + explicit refusal path |
| Single fixed document | Upload any PDF as a new knowledge base |
| No evaluation harness | Benchmark suite + smoke tests + analytics |

## 🗂️ Project structure

```
hindawi-ask/
├── streamlit_app.py               # Chat UI (endpoint mode + embedded cloud mode)
├── main.py                        # FastAPI backend: /health /stats /documents /ask /benchmark
├── rag_engine.py                  # Hybrid retrieval + grounded answering
├── evaluate.py                    # 8-case benchmark with hallucination probes
├── test_rag.py                    # Smoke tests
├── run_all.py                     # One-command launcher (backend + UI, optional ngrok)
├── connect_ngrok.py               # Clipboard-token ngrok tunnel helper for live demos
├── bootstrap_run.py               # Install deps, then launch (IDLE/double-click friendly)
├── run_hindawi_ask.bat            # Windows launcher
├── Lab_Task_4_Hindawi_Ask.ipynb   # Notebook version for form submission
├── PRESENTATION.md                # Two-minute presentation script + likely questions
├── requirements.txt
├── .env.example                   # Optional GEMINI_API_KEY / API_URL placeholders
├── .streamlit/config.toml         # Streamlit theme
└── data/
    └── Tips Hindawi University Info.pdf
```

## 🧰 Tech stack

Python · Streamlit · FastAPI · Uvicorn · ngrok · scikit-learn (TF-IDF) ·
PyMuPDF · pandas · NumPy · Pydantic

## ⚠️ Limitations & next steps

- TF-IDF is lexical: it matches words, not deep meaning. The natural upgrade
  is dense embeddings (e.g. sentence-transformers) with a vector store such
  as FAISS/Chroma, keeping the same API and UI.
- Answers are extractive by default for reliability; the optional Gemini
  layer only rephrases retrieved facts and keeps citations.
- Uploaded documents live in memory for the session; persistent multi-user
  storage would need a database and authentication.

## 📄 License

MIT — see [LICENSE](LICENSE).
