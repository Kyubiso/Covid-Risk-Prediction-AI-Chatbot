from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.explain import (
    explain_covid_risk,
    explain_death_risk,
    explain_hospitalization_risk,
)
from src.rag.generator import generate_medical_rag_answer
from src.rag.retriever import retrieve_medical_context
from src.tools.predict import (
    predict_covid_risk,
    predict_death_risk,
    predict_hospitalization_risk,
)


YES_NO_UNKNOWN_OPTIONS = {
    "Unknown / not provided": None,
    "Yes": "yes",
    "No": "no",
}


def format_prediction_label(value: int) -> str:
    return "Positive risk signal" if value == 1 else "Lower risk signal"


def render_probability_card(title: str, probability: float, prediction: int) -> None:
    st.metric(
        label=title,
        value=f"{probability:.1%}",
        help=format_prediction_label(prediction),
    )


def collect_patient_inputs() -> dict[str, Any]:
    st.subheader("Patient Assessment Form")
    st.caption(
        "Fill in the available patient information. You can leave uncertain fields as unknown."
    )

    col1, col2 = st.columns(2)
    with col1:
        sex_label = st.selectbox("Sex", ["Male", "Female"], index=0)
        age = st.number_input("Age", min_value=0, max_value=110, value=65, step=1)
        pneumonia = st.selectbox("Pneumonia", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=1)
        diabetes = st.selectbox("Diabetes", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0)
        copd = st.selectbox("COPD", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)
        asthma = st.selectbox("Asthma", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)
        inmsupr = st.selectbox("Immunosuppressed", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)

    with col2:
        pregnant = st.selectbox("Pregnant", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0)
        hipertension = st.selectbox("Hypertension", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0)
        other_disease = st.selectbox("Other Disease", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)
        cardiovascular = st.selectbox("Cardiovascular Disease", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)
        obesity = st.selectbox("Obesity", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0)
        renal_chronic = st.selectbox("Chronic Renal Disease", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)
        tobacco = st.selectbox("Tobacco Use", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2)

    return {
        "sex_male": "male" if sex_label == "Male" else "female",
        "age": age,
        "pneumonia": YES_NO_UNKNOWN_OPTIONS[pneumonia],
        "pregnant": YES_NO_UNKNOWN_OPTIONS[pregnant],
        "diabetes": YES_NO_UNKNOWN_OPTIONS[diabetes],
        "copd": YES_NO_UNKNOWN_OPTIONS[copd],
        "asthma": YES_NO_UNKNOWN_OPTIONS[asthma],
        "inmsupr": YES_NO_UNKNOWN_OPTIONS[inmsupr],
        "hipertension": YES_NO_UNKNOWN_OPTIONS[hipertension],
        "other_disease": YES_NO_UNKNOWN_OPTIONS[other_disease],
        "cardiovascular": YES_NO_UNKNOWN_OPTIONS[cardiovascular],
        "obesity": YES_NO_UNKNOWN_OPTIONS[obesity],
        "renal_chronic": YES_NO_UNKNOWN_OPTIONS[renal_chronic],
        "tobacco": YES_NO_UNKNOWN_OPTIONS[tobacco],
    }


def render_explanation_block(title: str, result: dict[str, Any]) -> None:
    st.markdown(f"### {title}")
    st.write(result["human_summary"])

    st.dataframe(result["top_visible_feature_contributions"], use_container_width=True)


def build_prediction_context_query(
    mode: str,
    patient_inputs: dict[str, Any],
) -> str:
    positive_signals: list[str] = []
    for key, value in patient_inputs.items():
        if key == "age":
            continue
        if value == "yes":
            positive_signals.append(key.replace("_", " "))

    signal_text = ", ".join(positive_signals) if positive_signals else "no listed comorbidities"
    return (
        f"What factors in official COVID documentation are relevant to {mode.lower()} "
        f"for a {int(patient_inputs['age'])}-year-old patient with {signal_text}?"
    )


def render_retrieved_context(retrieval_result: dict[str, Any]) -> None:
    st.markdown("### Supporting Medical Context")
    matches = retrieval_result.get("matches", [])
    if not matches:
        st.info("No matching document snippets were retrieved.")
        return

    for index, match in enumerate(matches, start=1):
        metadata = match.get("metadata", {})
        source_file = metadata.get("source_file", "unknown_source")
        page_number = metadata.get("page_number", "unknown_page")
        distance = match.get("distance", 0.0)
        with st.expander(
            f"Snippet {index}: {source_file} (page {page_number}, distance {distance:.4f})"
        ):
            st.write(match["document"])


def render_prediction_rag_support(mode: str, patient_inputs: dict[str, Any]) -> None:
    query = build_prediction_context_query(mode=mode, patient_inputs=patient_inputs)
    retrieval_result = retrieve_medical_context(query=query, top_k=3)
    render_retrieved_context(retrieval_result)


def render_combined_results(
    prediction_result: dict[str, Any],
    explanation_result: dict[str, Any],
) -> None:
    st.subheader("Prediction Results")
    col1, col2 = st.columns(2)
    with col1:
        render_probability_card(
            "Death Risk Probability",
            prediction_result["death_risk"]["probability"],
            prediction_result["death_risk"]["prediction"],
        )
    with col2:
        render_probability_card(
            "Hospitalization Risk Probability",
            prediction_result["hospitalization_risk"]["probability"],
            prediction_result["hospitalization_risk"]["prediction"],
        )

    render_explanation_block("Death Risk Explanation", explanation_result["death_explanation"])
    render_explanation_block(
        "Hospitalization Risk Explanation",
        explanation_result["hospitalization_explanation"],
    )


def render_single_result(
    title: str,
    prediction_result: dict[str, Any],
    explanation_result: dict[str, Any],
) -> None:
    st.subheader("Prediction Result")
    render_probability_card(
        title,
        prediction_result["probability"],
        prediction_result["prediction"],
    )
    render_explanation_block(f"{title} Explanation", explanation_result)


def run_prediction(mode: str, patient_inputs: dict[str, Any]) -> None:
    if mode == "Combined COVID Prediction":
        prediction_result = predict_covid_risk(**patient_inputs)
        explanation_result = explain_covid_risk(**patient_inputs)
        render_combined_results(prediction_result, explanation_result)
        return

    if mode == "Death Prediction":
        prediction_result = predict_death_risk(**patient_inputs)
        explanation_result = explain_death_risk(**patient_inputs)
        render_single_result(
            "Death Risk Probability",
            prediction_result,
            explanation_result,
        )
        return

    prediction_result = predict_hospitalization_risk(**patient_inputs)
    explanation_result = explain_hospitalization_risk(**patient_inputs)
    render_single_result(
        "Hospitalization Risk Probability",
        prediction_result,
        explanation_result,
    )


def render_form_tab() -> None:
    mode = st.radio(
        "Prediction Mode",
        ["Combined COVID Prediction", "Death Prediction", "Hospitalization Prediction"],
        horizontal=True,
    )

    with st.form("prediction_form"):
        patient_inputs = collect_patient_inputs()
        include_supporting_context = st.checkbox(
            "Attach supporting medical snippets from the indexed documents",
            value=False,
        )
        submitted = st.form_submit_button("Run Prediction", use_container_width=True)

    if submitted:
        try:
            with st.spinner("Running prediction and SHAP explanation..."):
                run_prediction(mode, patient_inputs)
            if include_supporting_context:
                with st.spinner("Retrieving supporting medical snippets..."):
                    render_prediction_rag_support(mode, patient_inputs)
        except Exception as exc:  # pragma: no cover - UI safety branch
            st.error(f"Prediction failed: {exc}")


def render_chatbot_tab() -> None:
    st.subheader("Medical Context Chat")
    st.caption(
        "Ask a COVID-related question. The app will retrieve relevant medical snippets "
        "from the indexed documents and can optionally ask Ollama to synthesize an answer."
    )

    with st.form("chatbot_form"):
        question = st.text_area(
            "Question",
            value="What conditions increase the risk of severe COVID-19 hospitalization?",
            height=120,
        )
        col1, col2 = st.columns(2)
        with col1:
            top_k = st.slider("Retrieved snippet count", min_value=2, max_value=6, value=4)
        with col2:
            use_ollama = st.checkbox("Generate answer with Ollama", value=False)
        submitted = st.form_submit_button("Search Medical Context", use_container_width=True)

    if not submitted:
        return

    try:
        if use_ollama:
            with st.spinner("Retrieving context and asking Ollama for an answer..."):
                rag_result = generate_medical_rag_answer(question=question, top_k=top_k)
            if rag_result["status"] == "ok":
                st.markdown("### Ollama Answer")
                st.write(rag_result["answer"])
            elif rag_result["status"] == "generation_error":
                st.warning(
                    "Retrieval worked, but Ollama generation failed. "
                    "Showing snippets below so you can still inspect the sources."
                )
                st.code(rag_result["error"], language="text")
            else:
                st.info(rag_result["answer"])
            render_retrieved_context(rag_result["retrieval"])
            return

        with st.spinner("Retrieving medical snippets..."):
            retrieval_result = retrieve_medical_context(query=question, top_k=top_k)
        render_retrieved_context(retrieval_result)
    except Exception as exc:  # pragma: no cover - UI safety branch
        st.error(f"RAG workflow failed: {exc}")


def main() -> None:
    st.set_page_config(page_title="COVID Risk Prediction Chatbot", layout="wide")
    st.title("COVID Epidemiological Risk Prediction System")
    st.caption(
        "Educational decision-support prototype. Not medical advice, diagnosis, or treatment."
    )

    st.warning(
        "This interface estimates statistical risk based on historical data. "
        "It does not provide diagnosis, treatment, or medical advice."
    )

    form_tab, chatbot_tab = st.tabs(["Prediction Form", "Chatbot"])
    with form_tab:
        render_form_tab()
    with chatbot_tab:
        render_chatbot_tab()


if __name__ == "__main__":
    main()
