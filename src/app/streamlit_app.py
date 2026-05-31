from __future__ import annotations

import streamlit as st


def main() -> None:
    st.set_page_config(page_title="COVID Risk Prediction Chatbot", layout="wide")
    st.title("COVID Epidemiological Risk Prediction System")
    st.caption(
        "Educational decision-support prototype. Not medical advice, diagnosis, or treatment."
    )

    st.info(
        "This is the initial application shell. The ML models, MCP tools, RAG pipeline, "
        "and agent orchestration will be connected in later steps."
    )

    st.subheader("Current state")
    st.write("- project structure created")
    st.write("- command-line entry points prepared")
    st.write("- UCloud-friendly relative paths prepared")


if __name__ == "__main__":
    main()
