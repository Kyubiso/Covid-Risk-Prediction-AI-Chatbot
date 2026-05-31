from __future__ import annotations


def retrieve_medical_context(query: str) -> dict[str, object]:
    return {
        "status": "not_implemented",
        "query": query,
        "message": "Retriever is not implemented yet. Build the vector index first.",
    }
