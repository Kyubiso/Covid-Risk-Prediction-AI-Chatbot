from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.retriever import retrieve_medical_context


TEST_QUERIES = [
    "What medical conditions increase the risk of severe COVID-19 hospitalization?",
    "How does age affect the risk of severe COVID-19 outcomes?",
    "What does WHO say about older people and COVID-19 risk?",
    "Which comorbidities are linked to worse COVID-19 outcomes?",
    "How is pneumonia related to severe COVID-19 illness?",
]


def print_result_block(query: str, result: dict[str, object]) -> None:
    print("=" * 100)
    print(f"QUERY: {query}")
    print("-" * 100)

    matches = result.get("matches", [])
    if not matches:
        print("No matches found.")
        return

    for index, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        snippet = match["document"][:500].replace("\n", " ").strip()
        print(f"[{index}] distance={match['distance']}")
        print(f"    file={metadata.get('source_file')}")
        print(f"    page={metadata.get('page_number')}")
        print(f"    chunk={metadata.get('page_chunk_index')}")
        print(f"    snippet={snippet}")
        print()


def main() -> None:
    for query in TEST_QUERIES:
        result = retrieve_medical_context(query=query, top_k=3)
        print_result_block(query, result)


if __name__ == "__main__":
    main()
