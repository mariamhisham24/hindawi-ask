"""Smoke tests for the Hindawi Ask engine. Run: python -m pytest -q"""

from pathlib import Path

from rag_engine import HindawiAsk

ENGINE = HindawiAsk(
    Path(__file__).parent / "data" / "Tips Hindawi University Info.pdf"
)


def test_document_is_indexed():
    stats = ENGINE.stats()
    assert stats["pages"] >= 3
    assert stats["chunks"] >= 15


def test_location_answer_is_grounded_with_citation():
    result = ENGINE.ask("Where is Tips Hindawi University located?")
    assert result.grounded
    assert "Middle East" in result.answer or "capital" in result.answer
    assert "[Page" in result.answer
    assert result.sources


def test_online_absence_is_not_hallucinated():
    result = ENGINE.ask("Does the university offer online programs?")
    assert "does not mention online" in result.answer


def test_scholarships_are_retrieved():
    result = ENGINE.ask("Is there financial aid for international students?")
    assert "Scholarship" in result.answer or "Grant" in result.answer


def test_arabic_question_retrieves_english_document():
    result = ENGINE.ask("إيه المنح المتاحة؟")
    assert result.sources
    assert result.confidence > 0
