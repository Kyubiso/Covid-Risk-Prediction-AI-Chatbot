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

CHAT_MESSAGES_KEY = "chat_messages"
CHAT_TOP_K_KEY = "chat_top_k"
CHAT_USE_OLLAMA_KEY = "chat_use_ollama"
CHAT_USE_PATIENT_CONTEXT_KEY = "chat_use_patient_context"
CHAT_DRAFT_KEY = "chat_draft"
CHAT_CLEAR_DRAFT_KEY = "chat_clear_draft"


def format_prediction_label(value: int) -> str:
    return "Positive risk signal" if value == 1 else "Lower risk signal"


def render_probability_card(title: str, probability: float, prediction: int) -> None:
    st.metric(
        label=title,
        value=f"{probability:.1%}",
        help=format_prediction_label(prediction),
    )


def inject_chat_styles() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1400px;
        }
        .chat-assistant-note {
            font-size: 0.9rem;
            color: #5d6470;
        }
        .chat-composer {
            margin-top: 0.85rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def initialize_chat_state() -> None:
    st.session_state.setdefault(CHAT_MESSAGES_KEY, [])
    st.session_state.setdefault(CHAT_TOP_K_KEY, 4)
    st.session_state.setdefault(CHAT_USE_OLLAMA_KEY, False)
    st.session_state.setdefault(CHAT_USE_PATIENT_CONTEXT_KEY, False)
    st.session_state.setdefault(CHAT_DRAFT_KEY, "")
    st.session_state.setdefault(CHAT_CLEAR_DRAFT_KEY, False)


def collect_patient_inputs(*, show_header: bool = True, key_prefix: str = "") -> dict[str, Any]:
    if show_header:
        st.subheader("Patient Assessment Form")
        st.caption(
            "Fill in the available patient information. You can leave uncertain fields as unknown."
        )

    col1, col2 = st.columns(2)
    with col1:
        sex_label = st.selectbox("Sex", ["Male", "Female"], index=0, key=f"{key_prefix}sex")
        age = st.number_input(
            "Age",
            min_value=0,
            max_value=110,
            value=65,
            step=1,
            key=f"{key_prefix}age",
        )
        pneumonia = st.selectbox(
            "Pneumonia",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=1,
            key=f"{key_prefix}pneumonia",
        )
        diabetes = st.selectbox(
            "Diabetes",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=0,
            key=f"{key_prefix}diabetes",
        )
        copd = st.selectbox("COPD", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2, key=f"{key_prefix}copd")
        asthma = st.selectbox("Asthma", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2, key=f"{key_prefix}asthma")
        inmsupr = st.selectbox(
            "Immunosuppressed",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=2,
            key=f"{key_prefix}inmsupr",
        )

    with col2:
        pregnant = st.selectbox("Pregnant", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0, key=f"{key_prefix}pregnant")
        hipertension = st.selectbox(
            "Hypertension",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=0,
            key=f"{key_prefix}hipertension",
        )
        other_disease = st.selectbox(
            "Other Disease",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=2,
            key=f"{key_prefix}other_disease",
        )
        cardiovascular = st.selectbox(
            "Cardiovascular Disease",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=2,
            key=f"{key_prefix}cardiovascular",
        )
        obesity = st.selectbox("Obesity", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=0, key=f"{key_prefix}obesity")
        renal_chronic = st.selectbox(
            "Chronic Renal Disease",
            list(YES_NO_UNKNOWN_OPTIONS.keys()),
            index=2,
            key=f"{key_prefix}renal_chronic",
        )
        tobacco = st.selectbox("Tobacco Use", list(YES_NO_UNKNOWN_OPTIONS.keys()), index=2, key=f"{key_prefix}tobacco")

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
    st.dataframe(result["top_visible_feature_contributions"], width="stretch")


def build_prediction_context_query(mode: str, patient_inputs: dict[str, Any]) -> str:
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
    from src.rag.retriever import retrieve_medical_context

    query = build_prediction_context_query(mode=mode, patient_inputs=patient_inputs)
    retrieval_result = retrieve_medical_context(query=query, top_k=3)
    st.markdown("### Supporting Medical Context")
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
    render_probability_card(title, prediction_result["probability"], prediction_result["prediction"])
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
        render_single_result("Death Risk Probability", prediction_result, explanation_result)
        return

    prediction_result = predict_hospitalization_risk(**patient_inputs)
    explanation_result = explain_hospitalization_risk(**patient_inputs)
    render_single_result("Hospitalization Risk Probability", prediction_result, explanation_result)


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
        submitted = st.form_submit_button("Run Prediction", width="stretch")

    if submitted:
        try:
            with st.spinner("Running prediction and SHAP explanation..."):
                run_prediction(mode, patient_inputs)
            if include_supporting_context:
                with st.spinner("Retrieving supporting medical snippets..."):
                    render_prediction_rag_support(mode, patient_inputs)
        except Exception as exc:  # pragma: no cover - UI safety branch
            st.error(f"Prediction failed: {exc}")


def render_selected_mode_card(result: dict[str, Any]) -> None:
    with st.expander("Selected mode", expanded=False):
        st.write(f"Mode: `{result.get('route', 'unknown')}`")
        st.write(result.get("decision_summary", "No decision summary available."))


def render_prediction_card(result: dict[str, Any]) -> None:
    prediction_result = result.get("prediction_result")
    if not prediction_result:
        return

    with st.expander("Prediction result", expanded=False):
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


def render_shap_card(result: dict[str, Any]) -> None:
    explanation_result = result.get("explanation_result")
    if not explanation_result:
        return

    with st.expander("SHAP explanation", expanded=False):
        if "death_explanation" in explanation_result:
            render_explanation_block("Death Risk Explanation", explanation_result["death_explanation"])
            render_explanation_block(
                "Hospitalization Risk Explanation",
                explanation_result["hospitalization_explanation"],
            )


def render_sources_card(result: dict[str, Any]) -> None:
    retrieval_result = result.get("retrieval_result")
    rag_result = result.get("rag_result")
    source_payload = retrieval_result
    if rag_result and rag_result.get("retrieval"):
        source_payload = rag_result["retrieval"]

    if not source_payload:
        return

    with st.expander("Supporting medical context", expanded=False):
        render_retrieved_context(source_payload)


def render_technical_issue_card(result: dict[str, Any]) -> None:
    technical_issues = result.get("technical_issues", [])
    if not technical_issues:
        return

    with st.expander("Technical issue", expanded=False):
        for issue in technical_issues:
            st.warning(issue)


def render_assistant_result_cards(result: dict[str, Any]) -> None:
    render_selected_mode_card(result)
    render_prediction_card(result)
    render_shap_card(result)
    render_sources_card(result)
    render_technical_issue_card(result)


def get_chat_history_for_agent() -> list[dict[str, str]]:
    history: list[dict[str, str]] = []
    for message in st.session_state[CHAT_MESSAGES_KEY]:
        history.append({"role": message["role"], "content": message["content"]})
    return history[-8:]


def build_assistant_message_from_exception(exc: Exception) -> dict[str, Any]:
    return {
        "status": "error",
        "route": "unknown",
        "assistant_message": (
            "The chat request could not be completed. You can try again or disable "
            "document generation if the request was long-running."
        ),
        "decision_summary": "The workflow failed before the router could finish the response.",
        "technical_issues": [str(exc)],
        "used_patient_features": False,
    }


def process_chat_message(prompt: str, patient_features: dict[str, Any] | None) -> dict[str, Any]:
    from src.agents.covid_agent import run_covid_agent

    chat_history = get_chat_history_for_agent()
    try:
        return run_covid_agent(
            user_message=prompt,
            patient_features=patient_features,
            chat_history=chat_history,
            top_k=st.session_state[CHAT_TOP_K_KEY],
            use_generation=st.session_state[CHAT_USE_OLLAMA_KEY],
        )
    except Exception as exc:  # pragma: no cover - UI safety branch
        return build_assistant_message_from_exception(exc)


def submit_chat_message(prompt: str, patient_features: dict[str, Any] | None) -> None:
    st.session_state[CHAT_MESSAGES_KEY].append({"role": "user", "content": prompt})
    with st.spinner("Running the selected workflow..."):
        result = process_chat_message(
            prompt=prompt,
            patient_features=patient_features,
        )
    st.session_state[CHAT_MESSAGES_KEY].append(
        {
            "role": "assistant",
            "content": result.get("assistant_message", "No assistant message was generated."),
            "result": result,
        }
    )
def render_chat_message(message: dict[str, Any], index: int) -> None:
    role = message["role"]
    content = message["content"]
    with st.chat_message(role):
        st.markdown(content)
    result = message.get("result")
    if role == "assistant" and result:
        render_assistant_result_cards(result)


def render_chat_patient_context_panel() -> dict[str, Any] | None:
    with st.expander("Patient assessment context", expanded=False):
        st.caption(
            "Enable this if the next chat message should be interpreted as a patient-specific request."
        )
        st.checkbox(
            "Use patient assessment context for new chat messages",
            key=CHAT_USE_PATIENT_CONTEXT_KEY,
        )
        if not st.session_state[CHAT_USE_PATIENT_CONTEXT_KEY]:
            st.info("Chat messages will be treated as general medical questions.")
            return None

        patient_inputs = collect_patient_inputs(show_header=False, key_prefix="chat_ctx_")
        st.caption("These values stay active for future chat messages until you change them or disable the context.")
        return patient_inputs


def render_chatbot_tab() -> None:
    initialize_chat_state()

    st.subheader("Clinical Assistant")
    st.caption(
        "Use the patient context form below for structured risk assessment, then ask for prediction, "
        "explanation, or official supporting evidence in the same chat."
    )

    patient_inputs = render_chat_patient_context_panel()

    settings_col1, settings_col2 = st.columns(2)
    with settings_col1:
        st.slider(
            "Retrieved snippet count",
            min_value=2,
            max_value=6,
            key=CHAT_TOP_K_KEY,
        )
    with settings_col2:
        st.checkbox("Generate answer with Ollama", key=CHAT_USE_OLLAMA_KEY)

    utility_col1, utility_col2 = st.columns(2)
    with utility_col1:
        if st.button("Clear chat history", width="stretch"):
            st.session_state[CHAT_MESSAGES_KEY] = []
            st.session_state[CHAT_DRAFT_KEY] = ""
            st.session_state[CHAT_CLEAR_DRAFT_KEY] = False
            st.rerun()
    with utility_col2:
        st.caption("The current message runs with built-in timeouts, so Streamlit STOP should interrupt cleanly.")

    chat_container = st.container(border=True)
    with chat_container:
        for index, message in enumerate(st.session_state[CHAT_MESSAGES_KEY]):
            render_chat_message(message, index)
        if not st.session_state[CHAT_MESSAGES_KEY]:
            with st.chat_message("assistant"):
                st.write(
                    "Ask about patient risk, request an explanation, or ask for official medical evidence."
                )
                st.caption(
                    "The assistant can combine prediction, SHAP explanation, document retrieval, and Ollama generation."
                )

    if st.session_state[CHAT_CLEAR_DRAFT_KEY]:
        st.session_state[CHAT_DRAFT_KEY] = ""
        st.session_state[CHAT_CLEAR_DRAFT_KEY] = False

    composer_container = st.container(border=True)
    with composer_container:
        st.text_area(
            "Message",
            key=CHAT_DRAFT_KEY,
            height=120,
            placeholder="Ask about patient risk, request an explanation, or ask for official medical evidence.",
            label_visibility="collapsed",
        )
        composer_col1, composer_col2 = st.columns([4, 1])
        with composer_col1:
            st.caption(
                "The message box starts higher when the chat is short and naturally moves down as the conversation grows."
            )
        with composer_col2:
            submitted = st.button(
                "Send",
                key="chat_send_button",
                width="stretch",
            )

    prompt = st.session_state[CHAT_DRAFT_KEY].strip()
    if submitted and prompt:
        submit_chat_message(
            prompt=prompt,
            patient_features=patient_inputs if st.session_state[CHAT_USE_PATIENT_CONTEXT_KEY] else None,
        )
        st.session_state[CHAT_CLEAR_DRAFT_KEY] = True
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="COVID Risk Prediction Chatbot", layout="wide")
    inject_chat_styles()
    st.title("COVID Epidemiological Risk Prediction System")
    st.caption(
        "Educational decision-support prototype. Not medical advice, diagnosis, or treatment."
    )

    st.warning(
        "This interface estimates statistical risk based on historical data. "
        "It does not provide diagnosis, treatment, or medical advice."
    )
    render_chatbot_tab()


if __name__ == "__main__":
    main()
