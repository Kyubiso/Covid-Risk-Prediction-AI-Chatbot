from __future__ import annotations

from functools import lru_cache
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from src.rag.generator import generate_medical_rag_answer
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
}


class AgentState(TypedDict, total=False):
    user_message: str
    patient_features: dict[str, Any] | None
    top_k: int
    use_generation: bool
    route: str
    retrieval_query: str
    prediction_result: dict[str, Any]
    explanation_result: dict[str, Any]
    retrieval_result: dict[str, Any]
    rag_result: dict[str, Any]
    error: str
    final_result: dict[str, Any]


def _normalize_message(message: str | None) -> str:
    return (message or "").strip().lower()


def _message_contains_any(message: str, keywords: set[str]) -> bool:
    return any(keyword in message for keyword in keywords)


def _build_prediction_context_query(patient_features: dict[str, Any], mode_label: str) -> str:
    positive_signals: list[str] = []
    for key, value in patient_features.items():
        if key == "age":
            continue
        if value == "yes":
            positive_signals.append(key.replace("_", " "))

    signal_text = ", ".join(positive_signals) if positive_signals else "no listed comorbidities"
    return (
        f"What factors in official COVID documentation are relevant to {mode_label} "
        f"for a {int(patient_features['age'])}-year-old patient with {signal_text}?"
    )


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
    route = decide_route(
        user_message=user_message,
        patient_features=patient_features,
        use_generation=use_generation,
    )

    retrieval_query = user_message.strip()
    if patient_features and not retrieval_query:
        retrieval_query = _build_prediction_context_query(patient_features, "combined COVID risk")
    elif patient_features and route in {"patient_full_context", "patient_retrieval_context"}:
        retrieval_query = _build_prediction_context_query(patient_features, "combined COVID risk")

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
        return {"error": f"prediction_error: {exc}"}


def run_explanation_node(state: AgentState) -> AgentState:
    patient_features = state.get("patient_features")
    if not patient_features:
        return {}
    try:
        return {"explanation_result": explain_covid_risk(**patient_features)}
    except Exception as exc:
        return {"error": f"explanation_error: {exc}"}


def run_retrieval_node(state: AgentState) -> AgentState:
    query = state.get("retrieval_query") or state.get("user_message", "")
    top_k = int(state.get("top_k", 4))
    try:
        return {"retrieval_result": retrieve_medical_context(query=query, top_k=top_k)}
    except Exception as exc:
        return {"error": f"retrieval_error: {exc}"}


def run_rag_node(state: AgentState) -> AgentState:
    query = state.get("retrieval_query") or state.get("user_message", "")
    top_k = int(state.get("top_k", 4))
    try:
        return {"rag_result": generate_medical_rag_answer(question=query, top_k=top_k)}
    except Exception as exc:
        return {"error": f"rag_error: {exc}"}


def finalize_node(state: AgentState) -> AgentState:
    route = state.get("route", "unknown")
    result: dict[str, Any] = {
        "status": "ok",
        "route": route,
        "user_message": state.get("user_message", ""),
        "used_patient_features": bool(state.get("patient_features")),
    }

    if "prediction_result" in state:
        result["prediction_result"] = state["prediction_result"]
    if "explanation_result" in state:
        result["explanation_result"] = state["explanation_result"]
    if "retrieval_result" in state:
        result["retrieval_result"] = state["retrieval_result"]
    if "rag_result" in state:
        result["rag_result"] = state["rag_result"]
    if "error" in state:
        result["status"] = "error"
        result["error"] = state["error"]

    result["decision_summary"] = _build_decision_summary(route)
    return {"final_result": result}


def _build_decision_summary(route: str) -> str:
    descriptions = {
        "patient_prediction": "The router chose structured risk prediction because patient features were provided.",
        "patient_explanation": "The router chose SHAP-based explanation because patient features were provided and the message requested interpretation.",
        "patient_full_context": "The router chose prediction explanation plus medical-document grounding because patient features were provided and supporting documentation was requested.",
        "patient_retrieval_context": "The router chose prediction explanation plus snippet retrieval because patient features were provided and document evidence was requested without generation.",
        "retrieval_only": "The router chose document retrieval because the request was knowledge-oriented and generation was disabled.",
        "rag_answer": "The router chose full RAG answer generation because the request was knowledge-oriented and generation was enabled.",
    }
    return descriptions.get(route, "The router used a fallback route.")


@lru_cache(maxsize=1)
def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("route_intent", route_intent)
    graph.add_node("run_prediction", run_prediction_node)
    graph.add_node("run_explanation", run_explanation_node)
    graph.add_node("run_retrieval", run_retrieval_node)
    graph.add_node("run_rag", run_rag_node)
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
    graph.add_edge("run_prediction", "finalize")
    graph.add_conditional_edges(
        "run_explanation",
        lambda state: state["route"],
        {
            "patient_explanation": "finalize",
            "patient_full_context": "run_rag",
            "patient_retrieval_context": "run_retrieval",
        },
    )
    graph.add_edge("run_retrieval", "finalize")
    graph.add_edge("run_rag", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


def run_covid_agent(
    *,
    user_message: str,
    patient_features: dict[str, Any] | None = None,
    top_k: int = 4,
    use_generation: bool = True,
) -> dict[str, Any]:
    graph = build_agent_graph()
    result = graph.invoke(
        {
            "user_message": user_message,
            "patient_features": patient_features,
            "top_k": top_k,
            "use_generation": use_generation,
        }
    )
    return result["final_result"]


def build_agent_summary() -> dict[str, object]:
    return {
        "status": "implemented",
        "message": (
            "A first LangGraph-based decision router is available. It can choose between "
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
    }
