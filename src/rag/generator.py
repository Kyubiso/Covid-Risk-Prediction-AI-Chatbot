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


def build_rag_prompt(
    question: str,
    context_matches: list[dict[str, Any]],
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    context_blocks: list[str] = []
    for index, match in enumerate(context_matches, start=1):
        metadata = match.get("metadata", {})
        source_file = metadata.get("source_file", "unknown_source")
        page_number = metadata.get("page_number", "unknown_page")
        context_blocks.append(
            f"[Source {index}] file={source_file}, page={page_number}\n{match['document']}"
        )

    joined_context = "\n\n".join(context_blocks)
    history_text = ""
    if chat_history:
        turns = []
        for item in chat_history[-4:]:
            role = item.get("role", "unknown").upper()
            content = item.get("content", "").strip()
            if content:
                turns.append(f"{role}: {content}")
        if turns:
            history_text = f"Recent conversation:\n" + "\n".join(turns) + "\n\n"

    return (
        "You are assisting with an educational COVID risk prediction prototype. "
        "Answer only using the supplied medical context. "
        "If the context is not sufficient, say that clearly. "
        "Do not provide diagnosis or treatment instructions. "
        "Keep the answer concise and mention the most relevant source filenames.\n\n"
        f"{history_text}"
        f"Question:\n{question}\n\n"
        f"Medical context:\n{joined_context}\n\n"
        "Answer:"
    )


def build_structured_response_prompt(
    *,
    user_message: str,
    prediction_result: dict[str, Any] | None = None,
    explanation_result: dict[str, Any] | None = None,
    retrieval_result: dict[str, Any] | None = None,
    rag_result: dict[str, Any] | None = None,
    technical_issues: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    history_text = ""
    if chat_history:
        turns = []
        for item in chat_history[-4:]:
            role = item.get("role", "unknown").upper()
            content = item.get("content", "").strip()
            if content:
                turns.append(f"{role}: {content}")
        if turns:
            history_text = "Recent conversation:\n" + "\n".join(turns) + "\n\n"

    sections: list[str] = []
    if prediction_result:
        sections.append(f"Prediction summary:\n{prediction_result}")
    if explanation_result:
        sections.append(f"SHAP explanation summary:\n{explanation_result}")
    if retrieval_result:
        sections.append(f"Retrieved snippets summary:\n{retrieval_result}")
    if rag_result:
        sections.append(f"RAG answer summary:\n{rag_result}")
    if technical_issues:
        sections.append(f"Technical issues:\n{technical_issues}")

    joined_sections = "\n\n".join(sections) if sections else "No structured data available."
    return (
        "You are assisting with an educational COVID risk prediction prototype. "
        "Write one concise assistant answer in English for the user. "
        "Use the supplied structured outputs only. "
        "Do not invent medical facts. "
        "Do not provide diagnosis or treatment instructions. "
        "If there are technical issues, acknowledge them briefly but still mention available results. "
        "Keep the tone natural and cohesive.\n\n"
        f"{history_text}"
        f"User message:\n{user_message}\n\n"
        f"Structured outputs:\n{joined_sections}\n\n"
        "Assistant answer:"
    )


def generate_medical_rag_answer(
    question: str,
    top_k: int = 4,
    chat_history: list[dict[str, str]] | None = None,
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

    prompt = build_rag_prompt(
        question=question,
        context_matches=matches,
        chat_history=chat_history,
    )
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


def generate_structured_clinical_answer(
    *,
    user_message: str,
    prediction_result: dict[str, Any] | None = None,
    explanation_result: dict[str, Any] | None = None,
    retrieval_result: dict[str, Any] | None = None,
    rag_result: dict[str, Any] | None = None,
    technical_issues: list[str] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    model_name: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
) -> dict[str, Any]:
    prompt = build_structured_response_prompt(
        user_message=user_message,
        prediction_result=prediction_result,
        explanation_result=explanation_result,
        retrieval_result=retrieval_result,
        rag_result=rag_result,
        technical_issues=technical_issues,
        chat_history=chat_history,
    )
    chat_model = _load_chat_model(model_name=model_name, base_url=base_url)
    try:
        response = chat_model.invoke(prompt)
    except Exception as exc:
        return {
            "status": "generation_error",
            "answer": None,
            "error": str(exc),
            "model_name": model_name,
            "base_url": base_url,
        }

    return {
        "status": "ok",
        "answer": response.content,
        "model_name": model_name,
        "base_url": base_url,
    }
