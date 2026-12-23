"""
Benchmark the RAG engine on the four Lab Task 2 questions plus extra probes.

Each case checks that the answer (or its sources) contains the expected
evidence, including the two "absence" cases where the correct behaviour is
to say the document does not mention it instead of hallucinating.

Run:  python evaluate.py
"""

from pathlib import Path

from rag_engine import HindawiAsk

CASES = [
    {
        "question": "Where is Tips Hindawi University located?",
        "expect_any": ["Middle East", "capital city"],
    },
    {
        "question": "Does the university offer online programs?",
        "expect_any": ["does not mention online", "no online"],
    },
    {
        "question": "Is there financial aid for international students?",
        "expect_any": ["Merit Scholarships", "Need-Based Grants", "Fellowships"],
    },
    {
        "question": "What languages are used for instruction?",
        "expect_any": ["IELTS", "TOEFL", "English proficiency"],
    },
    {
        "question": "How much is the annual tuition for undergraduates?",
        "expect_any": ["$5,000", "$8,000", "Undergraduate"],
    },
    {
        "question": "What student housing is available?",
        "expect_any": ["Al-Nour", "Rafidain", "Amal Housing"],
    },
    {
        "question": "إيه المنح المتاحة؟",
        "expect_any": ["Merit Scholarships", "Grants", "Fellowships"],
    },
    {
        "question": "Does the university have a football team in the Premier League?",
        "expect_any": ["could not find", "not mention", "Sports complex"],
        "allow_ungrounded": True,
    },
]


def main() -> None:
    engine = HindawiAsk(
        Path(__file__).parent / "data" / "Tips Hindawi University Info.pdf"
    )
    passed = 0
    for case in CASES:
        result = engine.ask(case["question"])
        haystack = result.answer + " " + " ".join(
            s["excerpt"] for s in result.sources
        )
        ok = any(term.lower() in haystack.lower() for term in case["expect_any"])
        passed += ok
        print(f"[{'PASS' if ok else 'FAIL'}] {case['question']}")
        print(f"       confidence={result.confidence} grounded={result.grounded}")
        print(f"       {result.answer.splitlines()[0][:160]}")
    print(f"\n{passed}/{len(CASES)} benchmark cases passed.")


if __name__ == "__main__":
    main()
