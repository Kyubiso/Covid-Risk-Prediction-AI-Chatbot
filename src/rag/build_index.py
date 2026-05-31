from __future__ import annotations

from src.utils.paths import ensure_project_directories


def main() -> None:
    paths = ensure_project_directories()
    print("RAG index builder placeholder")
    print(f"Expected source documents directory: {paths.knowledge_base}")
    print(f"Expected vector store directory: {paths.vector_store}")
    print("Next step: parse medical documents, chunk them, embed them, and save an index.")


if __name__ == "__main__":
    main()
