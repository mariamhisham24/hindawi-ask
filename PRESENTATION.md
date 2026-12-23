# How to present Hindawi Ask (2 minutes)

## Opening (20 seconds)
"For Lab Task 4 I chose my Lab Task 2 RAG system and turned it into a real
application called Hindawi Ask. The Streamlit UI sends every question over
HTTP to a FastAPI endpoint exposed with ngrok, and the endpoint returns a
grounded answer with page citations, a confidence score, and the sources."

## Live demo (60 seconds)
1. Ask: **"Is there financial aid for international students?"**
   Point at the citations and open **Sources used** to show the retrieved
   sections and their similarity scores.
2. Ask in Arabic: **"إيه المنح المتاحة؟"**
   Explain the Arabic→English keyword mapping that lets an Arabic question
   retrieve from the English document.
3. Ask: **"Does the university offer online programs?"**
   Explain the absence check: the system searches the whole document and
   says the information is not there instead of hallucinating.
4. Optionally open `<ngrok-url>/docs` and call `POST /ask` from Swagger to
   prove the UI is really talking to an endpoint.

## Technical choices (30 seconds)
- Hybrid retrieval: word TF-IDF (1–2 grams) for terminology plus character
  TF-IDF (3–5 grams) so typos and partial words still match.
- Section-aware chunking keeps headings and page numbers, which is what
  makes citations possible.
- Extractive answering by default: reliable and free. Gemini is optional
  and only rephrases retrieved facts.
- Evaluation: `evaluate.py` passes 8/8 cases, including a hallucination
  probe; `test_rag.py` has 5 smoke tests.

## Likely questions
- **Why not embeddings?** TF-IDF is transparent and fast for one small
  document; embeddings + FAISS are the stated next step behind the same API.
- **How do you prevent hallucination?** Answers are composed only from
  retrieved sentences, every claim carries a citation, low-confidence
  questions return "not in the document", and absence questions are checked
  against the full text.
- **What does ngrok do here?** It gives the local FastAPI server a public
  HTTPS URL, so the Streamlit UI (or Swagger, or any client) calls the
  endpoint over the internet instead of importing the code directly.
- **What would you add next?** Dense embeddings, multiple documents with
  per-document citations, and answer feedback logging for evaluation.

## Version 2 demo moments (pick two)
- **Typo test**: switch retrieval to "Word TF-IDF only" and ask
  "What scholorships are availble?" — it fails. Switch back to Hybrid and
  ask again — it answers with citations. That is why the retriever is hybrid.
- **Your own PDF**: upload any PDF in the sidebar, watch it get indexed,
  and ask a question about it live.
- **Benchmark tab**: run the 8-case evaluation in front of them, including
  the hallucination probe that the system correctly refuses.
- **Analytics tab**: section sizes, session confidence and latency.
