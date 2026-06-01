from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.rag.generator import (
    generate_medical_rag_answer,
    generate_structured_clinical_answer,
)
from src.rag.retriever import retrieve_medical_context
from src.tools.explain import explain_covid_risk
from src.tools.predict import predict_covid_risk


EXPLAIN_KEYWORDS = {
    "explain",
    "why",
    "reason",
    "because",
    "interpret",
    "shap",
    "influence",
    "contribution",
    "justify",
    "how did you get",
    "how was this calculated",
}

RAG_KEYWORDS = {
    "who",
    "cdc",
    "document",
    "documents",
    "guideline",
    "guidelines",
    "source",
    "sources",
    "official",
    "paper",
    "papers",
    "literature",
    "medical context",
    "evidence",
    "study",
    "studies",
    "support this",
}

PREDICTION_KEYWORDS = {
    "predict",
    "prediction",
    "risk",
    "probability",
    "hospitalization",
    "death",
    "patient",
    "assessment",
    "estimate",
    "chance",
    "high risk",
    "low risk",
}

SHORT_FOLLOWUP_PREFIXES = {
    "and",
    "what about",
    "how about",
    "why",
    "explain",
    "support",
    "sources",
}

RETRIEVAL_TIMEOUT_SECONDS = 20
RAG_TIMEOUT_SECONDS = 60


class AgentState(TypedDict, total=False):
    user_message: str
    patient_features: dict[str, Any] | None
    chat_history: list[dict[str, str]]
    top_k: int
    use_generation: bool
    route: str
    retrieval_query: str
    prediction_result: dict[str, Any]
    explanation_result: dict[str, Any]
    retrieval_result: dict[str, Any]
    rag_result: dict[str, Any]
    llm_summary_result: dict[str, Any]
    errors: list[str]
    final_result: dict[str, Any]


def _normalize_message(message: str | None) -> str:
    return (message or "").strip().lower()


def _message_contains_any(message: str, keywords: set[str]) -> bool:
    return any(keyword in message for keyword in keywords)


def _extract_recent_user_messages(chat_history: list[dict[str, str]] | None) -> list[str]:
    if not chat_history:
        return []
    user_messages = []
    for item in chat_history:
        if item.get("role") == "user":
            content = item.get("content", "").strip()
            if content:
                user_messages.append(content)
    return user_messages[-3:]


def _contextualize_query(user_message: str, chat_history: list[dict[str, str]] | None) -> str:
    stripped = user_message.strip()
    normalized = stripped.lower()
    if not stripped:
        return stripped

    if len(stripped) > 50:
        return stripped

    if not any(normalized.startswith(prefix) for prefix in SHORT_FOLLOWUP_PREFIXES):
        return stripped

    recent_user_messages = _extract_recent_user_messages(chat_history)
    if not recent_user_messages:
        return stripped

    previous_context = " ".join(recent_user_messages[-2:])
    return f"{previous_context}\nFollow-up question: {stripped}"


def _build_prediction_context_query(
    patient_features: dict[str, Any],
    mode_label: str,
    chat_history: list[dict[str, str]] | None = None,
) -> str:
    positive_signals: list[str] = []
    for key, value in patient_features.items():
        if key == "age":
            continue
        if value == "yes":
            positive_signals.append(key.replace("_", " "))

    signal_text = ", ".join(positive_signals) if positive_signals else "no listed comorbidities"
    query = (
        f"What factors in official COVID documentation are relevant to {mode_label} "
        f"for a {int(patient_features['age'])}-year-old patient with {signal_text}?"
    )
    recent_user_messages = _extract_recent_user_messages(chat_history)
    if recent_user_messages:
        query = f"{query}\nRecent conversation: {' '.join(recent_user_messages[-2:])}"
    return query


def _call_with_timeout(timeout_seconds: int, func, /, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        return future.result(timeout=timeout_seconds)


def _append_error(state: AgentState, error_message: str) -> list[str]:
    return [*state.get("errors", []), error_message]


def decide_route(
    user_message: str,
    patient_features: dict[str, Any] | None,
    use_generation: bool,
) -> str:
    normalized = _normalize_message(user_message)
    has_patient_data = bool(patient_features)

    wants_explanation = _message_contains_any(normalized, EXPLAIN_KEYWORDS)
    wants_documents = _message_contains_any(normalized, RAG_KEYWORDS)
    wants_prediction = _message_contains_any(normalized, PREDICTION_KEYWORDS)

    if has_patient_data and wants_documents:
        return "patient_full_context" if use_generation else "patient_retrieval_context"
    if has_patient_data and wants_explanation:
        return "patient_explanation"
    if has_patient_data and (wants_prediction or not normalized):
        return "patient_prediction"
    if wants_documents:
        return "rag_answer" if use_generation else "retrieval_only"
    if wants_explanation and not has_patient_data:
        return "rag_answer" if use_generation else "retrieval_only"
    return "rag_answer" if use_generation else "retrieval_only"


def route_intent(state: AgentState) -> AgentState:
    user_message = state.get("user_message", "")
    patient_features = state.get("patient_features")
    use_generation = bool(state.get("use_generation", True))
    chat_history = state.get("chat_history", [])
    route = decide_route(
        user_message=user_message,
        patient_features=patient_features,
        use_generation=use_generation,
    )

    retrieval_query = _contextualize_query(user_message, chat_history)
    if patient_features and not retrieval_query:
        retrieval_query = _build_prediction_context_query(
            patient_features,
            "combined COVID risk",
            chat_history,
        )
    elif patient_features and route in {"patient_full_context", "patient_retrieval_context"}:
        retrieval_query = _build_prediction_context_query(
            patient_features,
            "combined COVID risk",
            chat_history,
        )

    return {
        "route": route,
        "retrieval_query": retrieval_query,
    }


def run_prediction_node(state: AgentState) -> AgentState:
    patient_features = state.get("patient_features")
    if not patient_features:
        return {}
    try:
        return {"prediction_result": predict_covid_risk(**patient_features)}
    except Exception as exc:
        return {"errors": _append_error(state, f"Prediction failed: {exc}")}


def run_explanation_node(state: AgentState) -> AgentState:
    patient_features = state.get("patient_features")
    if not patient_features:
        return {}
    try:
        return {"explanation_result": explain_covid_risk(**patient_features)}
    except Exception as exc:
        return {"errors": _append_error(state, f"Explanation failed: {exc}")}


def run_retrieval_node(state: AgentState) -> AgentState:
    query = state.get("retrieval_query") or state.get("user_message", "")
    top_k = int(state.get("top_k", 4))
    try:
        retrieval_result = _call_with_timeout(
            RETRIEVAL_TIMEOUT_SECONDS,
            retrieve_medical_context,
            query=query,
            top_k=top_k,
        )
        return {"retrieval_result": retrieval_result}
    except TimeoutError:
        return {"errors": _append_error(state, "Supporting document retrieval timed out.")}
    except Exception as exc:
        return {"errors": _append_error(state, f"Supporting document retrieval failed: {exc}")}


def run_rag_node(state: AgentState) -> AgentState:
    query = state.get("retrieval_query") or state.get("user_message", "")
    top_k = int(state.get("top_k", 4))
    chat_history = state.get("chat_history", [])
    try:
        rag_result = _call_with_timeout(
            RAG_TIMEOUT_SECONDS,
            generate_medical_rag_answer,
            question=query,
            top_k=top_k,
            chat_history=chat_history,
        )
        return {"rag_result": rag_result}
    except TimeoutError:
        return {"errors": _append_error(state, "Ollama answer generation timed out.")}
    except Exception as exc:
        return {"errors": _append_error(state, f"Ollama answer generation failed: {exc}")}


def run_llm_summary_node(state: AgentState) -> AgentState:
    try:
        llm_summary_result = _call_with_timeout(
            RAG_TIMEOUT_SECONDS,
            generate_structured_clinical_answer,
            user_message=state.get("user_message", ""),
            prediction_result=state.get("prediction_result"),
            explanation_result=state.get("explanation_result"),
            retrieval_result=state.get("retrieval_result"),
            rag_result=state.get("rag_result"),
            technical_issues=list(state.get("errors", [])),
            chat_history=state.get("chat_history", []),
        )
        if llm_summary_result.get("status") == "generation_error":
            return {
                "llm_summary_result": llm_summary_result,
                "errors": _append_error(
                    state,
                    f"LLM response composition failed: {llm_summary_result.get('error', 'unknown error')}",
                ),
            }
        return {"llm_summary_result": llm_summary_result}
    except TimeoutError:
        return {"errors": _append_error(state, "LLM response composition timed out.")}
    except Exception as exc:
        return {"errors": _append_error(state, f"LLM response composition failed: {exc}")}


def _summarize_prediction(prediction_result: dict[str, Any]) -> str:
    death = prediction_result["death_risk"]
    hospitalization = prediction_result["hospitalization_risk"]
    return (
        f"The estimated death risk is {death['probability']:.1%}, and the estimated "
        f"hospitalization risk is {hospitalization['probability']:.1%}."
    )


def _summarize_explanation(explanation_result: dict[str, Any]) -> str:
    death_summary = explanation_result["death_explanation"]["human_summary"]
    hospitalization_summary = explanation_result["hospitalization_explanation"]["human_summary"]
    return f"{death_summary} {hospitalization_summary}"


def _summarize_retrieval(retrieval_result: dict[str, Any]) -> str:
    match_count = len(retrieval_result.get("matches", []))
    if match_count == 0:
        return "No supporting medical snippets were retrieved from the indexed documents."
    return f"I found {match_count} supporting medical snippets from the indexed official documentation."


def _build_decision_summary(route: str) -> str:
    descriptions = {
        "patient_prediction": "Used structured prediction because patient assessment data was provided.",
        "patient_explanation": "Used SHAP explanation because the request asked why the model produced its result.",
        "patient_full_context": "Used explanation plus grounded document support because both patient data and official-source support were requested.",
        "patient_retrieval_context": "Used explanation plus retrieved snippets because supporting official sources were requested without text generation.",
        "retrieval_only": "Used document retrieval because the request was knowledge-oriented and answer generation was disabled.",
        "rag_answer": "Used full RAG generation because the request was knowledge-oriented and answer generation was enabled.",
    }
    return descriptions.get(route, "The router used a fallback route.")


def _build_assistant_message(
    route: str,
    prediction_result: dict[str, Any] | None,
    explanation_result: dict[str, Any] | None,
    retrieval_result: dict[str, Any] | None,
    rag_result: dict[str, Any] | None,
    technical_issues: list[str],
    llm_summary_result: dict[str, Any] | None = None,
) -> str:
    if llm_summary_result and llm_summary_result.get("status") == "ok" and llm_summary_result.get("answer"):
        return str(llm_summary_result["answer"]).strip()

    has_any_output = any(
        [
            prediction_result,
            explanation_result,
            retrieval_result,
            rag_result,
        ]
    )

    if rag_result and rag_result.get("status") == "ok" and rag_result.get("answer"):
        if prediction_result or explanation_result:
            clinical_summary = ""
            if prediction_result:
                clinical_summary = _summarize_prediction(prediction_result)
            elif explanation_result:
                clinical_summary = _summarize_explanation(explanation_result)
            return f"{clinical_summary} {rag_result['answer']}".strip()
        return str(rag_result["answer"]).strip()

    parts: list[str] = []
    if prediction_result:
        parts.append(_summarize_prediction(prediction_result))
    if explanation_result:
        parts.append(_summarize_explanation(explanation_result))
    if retrieval_result:
        parts.append(_summarize_retrieval(retrieval_result))
    elif rag_result and rag_result.get("retrieval"):
        parts.append(_summarize_retrieval(rag_result["retrieval"]))

    if technical_issues and has_any_output:
        parts.append("Some parts of the workflow could not be completed, but I am showing the results that are available.")

    if parts:
        return " ".join(parts)

    return (
        "I could not complete the requested workflow. "
        "Please review the technical issue details and try again."
    )


def finalize_node(state: AgentState) -> AgentState:
    route = state.get("route", "unknown")
    prediction_result = state.get("prediction_result")
    explanation_result = state.get("explanation_result")
    retrieval_result = state.get("retrieval_result")
    rag_result = state.get("rag_result")
    llm_summary_result = state.get("llm_summary_result")
    technical_issues = list(state.get("errors", []))

    if rag_result and rag_result.get("status") == "generation_error":
        technical_issues.append("Ollama generation failed, but retrieved snippets are still available.")
    if rag_result and rag_result.get("status") == "no_context":
        technical_issues.append("No relevant indexed medical context was found for this request.")

    result: dict[str, Any] = {
        "status": "error" if technical_issues and not any(
            [prediction_result, explanation_result, retrieval_result, rag_result]
        ) else "ok",
        "route": route,
        "user_message": state.get("user_message", ""),
        "used_patient_features": bool(state.get("patient_features")),
        "decision_summary": _build_decision_summary(route),
        "technical_issues": technical_issues,
    }

    if prediction_result:
        result["prediction_result"] = prediction_result
    if explanation_result:
        result["explanation_result"] = explanation_result
    if retrieval_result:
        result["retrieval_result"] = retrieval_result
    if rag_result:
        result["rag_result"] = rag_result
    if llm_summary_result:
        result["llm_summary_result"] = llm_summary_result

    result["assistant_message"] = _build_assistant_message(
        route=route,
        prediction_result=prediction_result,
        explanation_result=explanation_result,
        retrieval_result=retrieval_result,
        rag_result=rag_result,
        technical_issues=technical_issues,
        llm_summary_result=llm_summary_result,
    )
    return {"final_result": result}


@lru_cache(maxsize=1)
def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route_intent", route_intent)
    graph.add_node("run_prediction", run_prediction_node)
    graph.add_node("run_explanation", run_explanation_node)
    graph.add_node("run_retrieval", run_retrieval_node)
    graph.add_node("run_rag", run_rag_node)
    graph.add_node("run_llm_summary", run_llm_summary_node)
    graph.add_node("finalize", finalize_node)

    graph.add_edge(START, "route_intent")
    graph.add_conditional_edges(
        "route_intent",
        lambda state: state["route"],
        {
            "patient_prediction": "run_prediction",
            "patient_explanation": "run_explanation",
            "patient_full_context": "run_explanation",
            "patient_retrieval_context": "run_explanation",
            "retrieval_only": "run_retrieval",
            "rag_answer": "run_rag",
        },
    )
    graph.add_conditional_edges(
        "run_prediction",
        lambda state: "run_llm_summary" if state.get("use_generation") else "finalize",
        {
            "run_llm_summary": "run_llm_summary",
            "finalize": "finalize",
        },
    )
    graph.add_conditional_edges(
        "run_explanation",
        lambda state: (
            "run_llm_summary"
            if state["route"] == "patient_explanation" and state.get("use_generation")
            else state["route"]
        ),
        {
            "patient_explanation": "finalize",
            "patient_full_context": "run_rag",
            "patient_retrieval_context": "run_retrieval",
            "run_llm_summary": "run_llm_summary",
        },
    )
    graph.add_edge("run_retrieval", "finalize")
    graph.add_conditional_edges(
        "run_rag",
        lambda state: "run_llm_summary" if state.get("patient_features") else "finalize",
        {
            "run_llm_summary": "run_llm_summary",
            "finalize": "finalize",
        },
    )
    graph.add_edge("run_llm_summary", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


def run_covid_agent(
    *,
    user_message: str,
    patient_features: dict[str, Any] | None = None,
    chat_history: list[dict[str, str]] | None = None,
    top_k: int = 4,
    use_generation: bool = True,
) -> dict[str, Any]:
    graph = build_agent_graph()
    result = graph.invoke(
        {
            "user_message": user_message,
            "patient_features": patient_features,
            "chat_history": chat_history or [],
            "top_k": top_k,
            "use_generation": use_generation,
        }
    )
    return result["final_result"]


def build_agent_summary() -> dict[str, object]:
    return {
        "status": "implemented",
        "message": (
            "A LangGraph-based decision router is available. It can choose between "
            "prediction, SHAP explanation, snippet retrieval, and RAG answer generation."
        ),
        "routes": [
            "patient_prediction",
            "patient_explanation",
            "patient_full_context",
            "patient_retrieval_context",
            "retrieval_only",
            "rag_answer",
        ],
        "timeouts": {
            "retrieval_seconds": RETRIEVAL_TIMEOUT_SECONDS,
            "rag_seconds": RAG_TIMEOUT_SECONDS,
        },
    }
