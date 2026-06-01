from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.generator import generate_medical_rag_answer


TEST_QUESTIONS = [
    "What conditions increase the risk of severe COVID-19 hospitalization?",
    "How does older age affect severe COVID-19 outcomes?",
    "What do the indexed medical documents say about pneumonia and severe COVID-19?",
]


def main() -> None:
    for question in TEST_QUESTIONS:
        result = generate_medical_rag_answer(question=question, top_k=3)
        print("=" * 100)
        print(f"QUESTION: {question}")
        print("-" * 100)
        print(f"STATUS: {result['status']}")

        if result["status"] == "ok":
            print("ANSWER:")
            print(result["answer"])
        else:
            print("ERROR OR INFO:")
            print(result.get("error") or result.get("answer"))

        print("\nSOURCES:")
        for index, match in enumerate(result["retrieval"]["matches"], start=1):
            metadata = match["metadata"]
            snippet = match["document"][:350].replace("\n", " ").strip()
            print(
                f"[{index}] file={metadata.get('source_file')} "
                f"page={metadata.get('page_number')} "
                f"distance={match.get('distance')}"
            )
            print(f"    snippet={snippet}")
        print()


if __name__ == "__main__":
    main()
