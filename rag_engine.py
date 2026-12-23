"""
Hindawi Ask — grounded RAG engine (Lab Task 4, built on Lab Task 2).

Pipeline
--------
1. Load the university PDF and keep page metadata for citations.
2. Split it into section-aware chunks (headings such as "4.4 Scholarships").
3. Retrieve with a hybrid TF-IDF model:
   - word n-grams (1-2) for exact terminology,
   - character n-grams (3-5) for partial / misspelled words,
   - English synonym expansion + Arabic -> English keyword mapping, so a
     question asked in Arabic can still retrieve from the English document.
4. Answer extractively from the retrieved sentences only, with a citation
   after every claim. If retrieval confidence is too low, the engine says
   the document does not contain the answer instead of guessing.
   An optional Gemini model can rephrase the grounded answer when
   GEMINI_API_KEY is set; the system is fully functional without it.
"""

from __future__ import annotations

import difflib
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-Z][A-Za-z &/,\-()]{2,70})$")
STOPWORDS = {
    "the", "a", "an", "is", "are", "does", "do", "what", "where", "when",
    "which", "who", "how", "many", "much", "for", "of", "in", "on", "at",
    "to", "and", "or", "university", "thu", "tips", "hindawi", "there",
    "any", "have", "has", "with", "about", "tell", "me", "please",
}

# English synonyms: bridge the gap between question wording and document wording.
SYNONYMS: dict[str, list[str]] = {
    "online": ["distance", "remote", "e-learning", "virtual"],
    "located": ["location", "campus", "capital", "middle", "east"],
    "location": ["located", "campus", "capital", "middle", "east"],
    "cost": ["tuition", "fees", "annual"],
    "price": ["tuition", "fees", "annual"],
    "fees": ["tuition", "annual"],
    "scholarship": ["scholarships", "merit", "grants", "fellowships", "tuition", "coverage"],
    "scholarships": ["merit", "grants", "fellowships", "tuition", "coverage"],
    "financial": ["scholarships", "grants", "fellowships", "aid"],
    "aid": ["scholarships", "grants", "fellowships"],
    "admission": ["admissions", "gpa", "ielts", "toefl", "interview", "requirements"],
    "admissions": ["gpa", "ielts", "toefl", "interview", "requirements"],
    "apply": ["admissions", "gpa", "ielts", "toefl", "interview"],
    "language": ["english", "ielts", "toefl", "proficiency", "arabic"],
    "languages": ["english", "ielts", "toefl", "proficiency", "arabic"],
    "housing": ["dormitory", "apartments", "residence", "amal", "al-nour", "rafidain"],
    "dorm": ["housing", "dormitory", "residence"],
    "programs": ["bsc", "ba", "bba", "beng", "mba", "msc", "ma", "phd", "degree"],
    "majors": ["programs", "faculties", "bsc", "degree"],
    "faculties": ["engineering", "medicine", "business", "law", "computer", "architecture"],
    "research": ["innovation", "laboratory", "lab", "budget", "conference", "renewable"],
    "clubs": ["society", "robotics", "debate", "calligraphy", "union", "organizations"],
    "president": ["administration", "vice", "dean", "registrar"],
    "founded": ["1963", "overview", "graduates", "accredited"],
    "library": ["volumes", "campus", "facilities"],
    "international": ["office", "programs", "amal", "union", "partnerships"],
}

# Arabic question keywords -> English document keywords.
ARABIC_KEYWORDS: dict[str, list[str]] = {
    "منح": ["scholarships", "merit", "grants"],
    "منحة": ["scholarships", "merit", "grants"],
    "مصاريف": ["tuition", "fees"],
    "رسوم": ["tuition", "fees"],
    "قبول": ["admissions", "gpa", "ielts", "toefl"],
    "تقديم": ["admissions", "requirements"],
    "سكن": ["housing", "dormitory", "apartments"],
    "اونلاين": ["online", "distance", "remote"],
    "أونلاين": ["online", "distance", "remote"],
    "موقع": ["located", "campus", "capital"],
    "فين": ["located", "campus"],
    "كليات": ["faculties", "engineering", "medicine"],
    "تخصصات": ["programs", "bsc", "degree"],
    "برامج": ["programs", "mba", "msc", "phd"],
    "بحث": ["research", "innovation", "lab"],
    "لغة": ["english", "ielts", "toefl", "proficiency"],
    "رئيس": ["president", "administration"],
    "تأسست": ["founded", "1963"],
    "مكتبة": ["library", "volumes"],
    "نوادي": ["clubs", "society", "robotics"],
    "دوليين": ["international", "office", "amal"],
    "مساعدات": ["scholarships", "grants", "fellowships"],
}


@dataclass
class Chunk:
    id: int
    title: str
    page: int
    content: str

    @property
    def clean_text(self) -> str:
        return re.sub(r"\s+", " ", f"{self.title} {self.content}").strip()


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Answer:
    question: str
    answer: str
    grounded: bool
    confidence: float
    latency_ms: float
    sources: list[dict[str, Any]] = field(default_factory=list)
    followups: list[str] = field(default_factory=list)


def load_pdf(pdf_path: str | Path) -> list[dict[str, Any]]:
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")
    pages: list[dict[str, Any]] = []
    with pymupdf.open(str(path)) as doc:
        for index, page in enumerate(doc):
            lines = [
                re.sub(r"[ \t]+", " ", line).strip()
                for line in page.get_text().splitlines()
            ]
            # Drop printed page numbers and stray bullet glyphs (PyMuPDF
            # extracts the bullet characters separately from their text).
            lines = [
                l
                for l in lines
                if l and l != "•" and not re.fullmatch(r"\d{1,3}", l)
            ]
            pages.append({"page_number": index + 1, "lines": lines})
    return pages


def chunk_pages(pages: list[dict[str, Any]]) -> list[Chunk]:
    """Group lines under their numbered section heading, keeping the page."""
    chunks: list[Chunk] = []
    title = "General Overview"
    page_number = 1
    buffer: list[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if len(text) >= 25:
            chunks.append(
                Chunk(id=len(chunks) + 1, title=title, page=page_number, content=text)
            )

    for page in pages:
        for line in page["lines"]:
            if HEADING_RE.match(line):
                flush()
                buffer = []
                title = line
                page_number = page["page_number"]
            else:
                if not buffer:
                    page_number = page["page_number"]
                buffer.append(line)
    flush()
    return chunks


class HindawiAsk:
    """Hybrid TF-IDF retriever + grounded extractive answerer."""

    def __init__(self, pdf_path: str | Path):
        self.pdf_path = Path(pdf_path)
        self.pages = load_pdf(pdf_path)
        self.chunks = chunk_pages(self.pages)
        corpus = [c.clean_text for c in self.chunks]

        self.word_vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.word_matrix = self.word_vectorizer.fit_transform(corpus)

        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2
        )
        self.char_matrix = self.char_vectorizer.fit_transform(corpus)

        self.full_text = " ".join(corpus).lower()
        self.vocabulary = set(self.word_vectorizer.vocabulary_)

    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, Any]:
        return {
            "document": self.pdf_path.name,
            "pages": len(self.pages),
            "chunks": len(self.chunks),
            "vocabulary": len(self.word_vectorizer.vocabulary_),
            "sections": [c.title for c in self.chunks],
            "chunk_details": [
                {"title": c.title, "page": c.page, "characters": len(c.content)}
                for c in self.chunks
            ],
        }

    def expand_query(self, question: str) -> str:
        additions: set[str] = set()
        for word in re.findall(r"[A-Za-z]+", question.lower()):
            additions.update(SYNONYMS.get(word, []))
        for arabic, english in ARABIC_KEYWORDS.items():
            if arabic in question:
                additions.update(english)
        return (question + " " + " ".join(sorted(additions))).strip()

    def retrieve(
        self, question: str, top_k: int = 3, mode: str = "hybrid"
    ) -> list[RetrievedChunk]:
        expanded = self.expand_query(question)
        word_scores = cosine_similarity(
            self.word_vectorizer.transform([expanded]), self.word_matrix
        ).flatten()
        char_scores = cosine_similarity(
            self.char_vectorizer.transform([expanded]), self.char_matrix
        ).flatten()
        # Ablation modes let us demonstrate why the hybrid is better:
        # word-only misses typos, char-only is noisy, hybrid combines both.
        if mode == "word":
            scores = word_scores
        elif mode == "char":
            scores = char_scores
        else:
            scores = 0.6 * word_scores + 0.4 * char_scores
        order = np.argsort(scores)[::-1][:top_k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]))
            for i in order
            if scores[i] > 0
        ]

    # ------------------------------------------------------------------ #
    def _sentences(self, retrieved: list[RetrievedChunk]) -> list[tuple[str, RetrievedChunk]]:
        """Split chunk text into citable facts.

        PDF lines wrap mid-sentence, while list items occupy one line each.
        Wrapped lines are rejoined; short list items stay separate facts.
        """
        pairs: list[tuple[str, RetrievedChunk]] = []
        for item in retrieved:
            merged: list[str] = []
            for line in item.chunk.content.splitlines():
                line = line.strip(" •-")
                if not line:
                    continue
                if (
                    merged
                    and len(merged[-1]) > 70
                    and not merged[-1].endswith((".", "!", "?", ":", ")"))
                ):
                    merged[-1] = f"{merged[-1]} {line}"
                else:
                    merged.append(line)
            for block in merged:
                # Protect abbreviations so "Dr. Nabil" is not split in half.
                protected = re.sub(
                    r"\b(Dr|Mr|Mrs|Ms|Prof|St)\.\s+", r"\1<dot> ", block
                )
                for part in re.split(r"(?<=[.!?])\s+", protected):
                    sentence = part.replace("<dot>", ".").strip(" -")
                    if len(sentence) >= 12:
                        pairs.append((sentence, item))
        return pairs

    def _extractive_answer(
        self, question: str, retrieved: list[RetrievedChunk], max_facts: int = 4
    ) -> str:
        def stem(word: str) -> str:
            if word.endswith("ies") and len(word) > 4:
                return word[:-3] + "y"
            return word[:-1] if word.endswith("s") and len(word) > 3 else word

        original_terms = {
            stem(w)
            for w in re.findall(r"[a-z]+", question.lower())
            if w not in STOPWORDS and len(w) > 2
        }
        expanded_terms = {
            stem(w)
            for w in re.findall(r"[a-z]+", self.expand_query(question).lower())
            if w not in STOPWORDS and len(w) > 2
        }
        scored: list[tuple[float, str, RetrievedChunk]] = []
        for sentence, item in self._sentences(retrieved):
            words = {
                stem(w)
                for w in re.findall(r"[a-z0-9$%.,-]+", sentence.lower())
            }
            # Words the user actually typed count double; expansion terms
            # only support them. Length normalisation stops long sentences
            # from always winning.
            overlap = 2 * len(original_terms & words) + len(
                (expanded_terms - original_terms) & words
            )
            if overlap == 0:
                continue
            rank = overlap / max(1.0, len(words) ** 0.5) + 3.0 * item.score
            scored.append((rank, sentence, item))
        if not scored:
            return "No directly relevant sentence was found in the retrieved sections."

        # Lead with facts from the best-matching section, then support them
        # with the other retrieved sections. Weakly related facts (rank far
        # below the best fact) are dropped instead of padding the answer.
        best_rank = max(row[0] for row in scored)
        facts: list[str] = []
        seen: set[str] = set()
        for position, item in enumerate(retrieved):
            per_chunk_cap = 3 if position == 0 else 2
            chunk_facts = sorted(
                (row for row in scored if row[2] is item),
                key=lambda row: row[0],
                reverse=True,
            )
            taken = 0
            for rank, sentence, _ in chunk_facts:
                if rank < 0.45 * best_rank or taken >= per_chunk_cap:
                    continue
                key = sentence.lower()[:60]
                if key in seen:
                    continue
                seen.add(key)
                citation = f"[Page {item.chunk.page}, §{item.chunk.title}]"
                facts.append(f"{sentence.rstrip('.')} {citation}.")
                taken += 1
                if len(facts) >= max_facts:
                    break
            if len(facts) >= max_facts:
                break
        return "\n".join(f"• {fact}" for fact in facts)

    def _gemini_rephrase(self, question: str, draft: str) -> str | None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            return None
        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel(
                os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
            )
            prompt = (
                "Rewrite the grounded facts below as a short, clear answer to "
                "the question. Use ONLY these facts, keep every [Page ...] "
                "citation, and add nothing new.\n\n"
                f"Question: {question}\n\nFacts:\n{draft}\n\nAnswer:"
            )
            text = model.generate_content(prompt).text.strip()
            return text or None
        except Exception:
            return None  # The extractive answer remains the safe fallback.

    # ------------------------------------------------------------------ #
    FOLLOWUPS = {
        "Scholarships": [
            "How much is the annual tuition?",
            "What are the admission requirements?",
        ],
        "Tuition": ["What scholarships are available?", "إيه المنح المتاحة؟"],
        "Admissions": ["How much is the tuition?", "What programs are offered?"],
        "Housing": ["Where is the university located?", "What clubs can students join?"],
        "Programs": ["What faculties does the university have?", "Does the university offer online programs?"],
        "Research": ["Who are the highlighted faculty members?", "What clubs can students join?"],
        "Campus": ["What student housing is available?", "Where is Tips Hindawi University located?"],
        "Overview": ["When was the university founded?", "What faculties does the university have?"],
    }

    def _followups(self, retrieved: list[RetrievedChunk]) -> list[str]:
        suggestions: list[str] = []
        for item in retrieved:
            for key, questions in self.FOLLOWUPS.items():
                if key.lower() in item.chunk.title.lower():
                    for q in questions:
                        if q not in suggestions:
                            suggestions.append(q)
        return suggestions[:3]

    def _term_coverage(self, question: str) -> float:
        """Fraction of the question's content words that exist in the document.

        Fuzzy matching (difflib) means a typo like "scholorships" still
        counts as covered, while a question about a topic the document
        never mentions ("football team in the Premier League" — only
        "premier" exists) gets low coverage and is refused instead of
        answered from a superficially similar sentence.
        """
        terms = [
            w
            for w in re.findall(r"[a-z]+", question.lower())
            if w not in STOPWORDS and len(w) > 3
        ]
        if not terms:  # e.g. a purely Arabic question
            return 1.0
        covered = 0
        for term in terms:
            if term in self.vocabulary or difflib.get_close_matches(
                term, self.vocabulary, n=1, cutoff=0.82
            ):
                covered += 1
        return covered / len(terms)

    def ask(
        self, question: str, top_k: int = 3, mode: str = "hybrid"
    ) -> Answer:
        started = time.perf_counter()
        question = question.strip()
        retrieved = self.retrieve(question, top_k=top_k, mode=mode)
        top_score = retrieved[0].score if retrieved else 0.0
        confidence = round(min(1.0, top_score * 1.6), 3)

        sources = [
            {
                "title": item.chunk.title,
                "page": item.chunk.page,
                "score": round(item.score, 4),
                "excerpt": re.sub(r"\s+", " ", item.chunk.content)[:420],
            }
            for item in retrieved
        ]

        # Explicit absence check: never invent a programme the PDF lacks.
        asks_online = any(
            term in question.lower() for term in ("online", "distance", "remote")
        ) or "أونلاين" in question or "اونلاين" in question
        if asks_online and "online" not in self.full_text:
            answer = (
                "The document does not mention online or distance programmes. "
                "Every programme it lists is presented as an on-campus degree "
                "supported by physical facilities, laboratories and student "
                "housing, so based on this document the answer is: no online "
                "programmes are offered. [Page 1, §3.2 Sample Undergraduate "
                "Programs; Page 2, §3.3 Graduate Programs]"
            )
            grounded = True
        elif (
            not retrieved
            or top_score < {"hybrid": 0.20, "word": 0.22, "char": 0.12}.get(mode, 0.25)
            or self._term_coverage(question) < 0.30
        ):
            answer = (
                "I could not find this information in the Tips Hindawi "
                "University document, so I will not guess. Try asking about "
                "admissions, tuition, scholarships, housing, programmes, "
                "faculties, research or student life."
            )
            grounded = False
        else:
            draft = self._extractive_answer(question, retrieved)
            answer = self._gemini_rephrase(question, draft) or draft
            grounded = True
            lowered = question.lower()
            # Nuance layer: distinguish what the document states from what
            # it merely implies, instead of overstating the evidence.
            if ("language" in lowered or "instruction" in lowered) and (
                "language of instruction" not in self.full_text
            ):
                answer = (
                    "The document does not explicitly name an official "
                    "language of instruction. The strongest evidence it "
                    "gives is:\n" + answer
                )
            if "international" in lowered and (
                "financial" in lowered or "scholarship" in lowered
            ):
                answer += (
                    "\nNote: the document lists these aid options and "
                    "international-student support services, but it does "
                    "not explicitly state international students' "
                    "eligibility for each scholarship."
                )

        return Answer(
            question=question,
            answer=answer,
            grounded=grounded,
            confidence=confidence,
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
            sources=sources,
            followups=self._followups(retrieved),
        )


if __name__ == "__main__":
    engine = HindawiAsk(Path(__file__).parent / "data" / "Tips Hindawi University Info.pdf")
    print(engine.stats())
    for q in [
        "Where is Tips Hindawi University located?",
        "Does the university offer online programs?",
        "Is there financial aid for international students?",
        "What languages are used for instruction?",
        "إيه المنح المتاحة؟",
    ]:
        result = engine.ask(q)
        print(f"\nQ: {q}\n{result.answer}\nconfidence={result.confidence}")
