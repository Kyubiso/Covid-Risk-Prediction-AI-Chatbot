from __future__ import annotations

import os
from typing import Any

from src.rag.retriever import retrieve_medical_context


DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def _load_chat_model(model_name: str, base_url: str):
    try:
        from langchain_ollama import ChatOllama
    except ImportError as exc:
        raise RuntimeError(
            "langchain-ollama is not installed. Run `pip install -r requirements.txt` first."
        ) from exc

    return ChatOllama(
        model=model_name,
        base_url=base_url,
        temperature=0.2,
        reasoning=False,
        num_predict=220,
        sync_client_kwargs={"timeout": 60},
    )


def build_rag_prompt(question: str, context_matches: list[dict[str, Any]]) -> str:
    context_blocks: list[str] = []
    for index, match in enumerate(context_matches, start=1):
        metadata = match.get("metadata", {})
        source_file = metadata.get("source_file", "unknown_source")
        page_number = metadata.get("page_number", "unknown_page")
        context_blocks.append(
            f"[Source {index}] file={source_file}, page={page_number}\n{match['document']}"
        )

    joined_context = "\n\n".join(context_blocks)
    return (
        "You are assisting with an educational COVID risk prediction prototype. "
        "Answer only using the supplied medical context. "
        "If the context is not sufficient, say that clearly. "
        "Do not provide diagnosis or treatment instructions. "
        "Keep the answer concise and mention the most relevant source filenames.\n\n"
        f"Question:\n{question}\n\n"
        f"Medical context:\n{joined_context}\n\n"
        "Answer:"
    )


def generate_medical_rag_answer(
    question: str,
    top_k: int = 4,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> dict[str, Any]:
    retrieval_result = retrieve_medical_context(query=question, top_k=top_k)
    matches = retrieval_result["matches"]

    if not matches:
        return {
            "status": "no_context",
            "question": question,
            "answer": "No relevant medical context was retrieved from the indexed documents.",
            "retrieval": retrieval_result,
            "model_name": model_name,
        }

    prompt = build_rag_prompt(question=question, context_matches=matches)
    chat_model = _load_chat_model(model_name=model_name, base_url=base_url)

    try:
        response = chat_model.invoke(prompt)
    except Exception as exc:
        return {
            "status": "generation_error",
            "question": question,
            "answer": None,
            "error": str(exc),
            "retrieval": retrieval_result,
            "model_name": model_name,
            "base_url": base_url,
        }

    return {
        "status": "ok",
        "question": question,
        "answer": response.content,
        "retrieval": retrieval_result,
        "model_name": model_name,
        "base_url": base_url,
    }
