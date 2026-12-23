"""
Hindawi Ask — FastAPI backend (Lab Task 4).

Endpoints
---------
GET  /health      service + document status
GET  /stats       index statistics (pages, chunks, sections) for a document
POST /documents   upload any PDF and index it as a new knowledge base
POST /ask         grounded answer + citations + sources + follow-ups
GET  /benchmark   run the evaluation suite and return pass/fail per case

Run locally:   uvicorn main:app --host 0.0.0.0 --port 8000
Expose it:     ngrok http 8000
API docs:      /docs
"""

import re
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from evaluate import CASES
from rag_engine import HindawiAsk

BASE_DIR = Path(__file__).parent
DEFAULT_PDF = BASE_DIR / "data" / "Tips Hindawi University Info.pdf"
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# In-memory registry of indexed documents. "default" is the Lab Task 2 PDF;
# uploaded PDFs get their own id so the UI can switch knowledge bases.
documents: dict[str, HindawiAsk] = {"default": HindawiAsk(DEFAULT_PDF)}

app = FastAPI(
    title="Hindawi Ask API",
    description=(
        "Grounded RAG with citations. Built for Lab Task 4 on top of the "
        "Lab Task 2 RAG system: Streamlit UI -> ngrok -> this endpoint."
    ),
    version="2.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(3, ge=1, le=6)
    document_id: str = "default"
    mode: Literal["hybrid", "word", "char"] = "hybrid"


class Source(BaseModel):
    title: str
    page: int
    score: float
    excerpt: str


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    confidence: float
    latency_ms: float
    sources: list[Source]
    followups: list[str]


def get_engine(document_id: str) -> HindawiAsk:
    engine = documents.get(document_id)
    if engine is None:
        raise HTTPException(status_code=404, detail=f"Unknown document_id: {document_id}")
    return engine


@app.get("/")
def root() -> dict:
    return {
        "service": "Hindawi Ask API",
        "status": "ok",
        "docs": "/docs",
        "endpoints": ["/health", "/stats", "/documents", "/ask", "/benchmark"],
        "documents": list(documents),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "documents_indexed": len(documents)}


@app.get("/stats")
def stats(document_id: str = "default") -> dict:
    return {"document_id": document_id, **get_engine(document_id).stats()}


@app.post("/documents")
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Index an uploaded PDF so questions can be asked about it immediately."""
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only PDF files are supported.")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="PDF is larger than 10 MB.")
    if not content.startswith(b"%PDF"):
        raise HTTPException(status_code=422, detail="File is not a valid PDF.")

    document_id = uuid.uuid4().hex[:8]
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(file.filename).name)
    saved_path = UPLOAD_DIR / f"{document_id}_{safe_name}"
    saved_path.write_bytes(content)
    try:
        engine = HindawiAsk(saved_path)
    except Exception as exc:  # unreadable / scanned-image-only PDF, etc.
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422, detail=f"Could not extract text from this PDF: {exc}"
        ) from exc
    if not engine.chunks:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422, detail="No readable text sections found in this PDF."
        )
    documents[document_id] = engine
    return {"document_id": document_id, **engine.stats()}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    if not request.question.strip():
        raise HTTPException(status_code=422, detail="Question must not be empty.")
    result = get_engine(request.document_id).ask(
        request.question, top_k=request.top_k, mode=request.mode
    )
    return AskResponse(
        question=result.question,
        answer=result.answer,
        grounded=result.grounded,
        confidence=result.confidence,
        latency_ms=result.latency_ms,
        sources=[Source(**source) for source in result.sources],
        followups=result.followups,
    )


@app.get("/benchmark")
def benchmark() -> dict:
    """Run the evaluation suite against the default document."""
    engine = documents["default"]
    rows = []
    for case in CASES:
        result = engine.ask(case["question"])
        haystack = result.answer + " " + " ".join(
            s["excerpt"] for s in result.sources
        )
        passed = any(
            term.lower() in haystack.lower() for term in case["expect_any"]
        )
        rows.append(
            {
                "question": case["question"],
                "passed": passed,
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
