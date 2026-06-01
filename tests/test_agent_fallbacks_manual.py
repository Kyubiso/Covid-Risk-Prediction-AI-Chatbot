from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.covid_agent import run_covid_agent


PATIENT_FEATURES = {
    "sex_male": "male",
    "age": 67,
    "pneumonia": "yes",
    "pregnant": None,
    "diabetes": "yes",
    "copd": "no",
    "asthma": "no",
    "inmsupr": "no",
    "hipertension": "yes",
    "other_disease": "no",
    "cardiovascular": "no",
    "obesity": "yes",
    "renal_chronic": "no",
    "tobacco": "no",
}


def print_result(label: str, result: dict[str, object]) -> None:
    print("=" * 100)
    print(label)
    print(f"ROUTE: {result.get('route')}")
    print(f"STATUS: {result.get('status')}")
    print(f"ASSISTANT MESSAGE: {result.get('assistant_message')}")
    print(f"TECHNICAL ISSUES: {result.get('technical_issues')}")
    print(f"HAS PREDICTION: {'prediction_result' in result}")
    print(f"HAS EXPLANATION: {'explanation_result' in result}")
    print(f"HAS RETRIEVAL: {'retrieval_result' in result}")
    print(f"HAS RAG: {'rag_result' in result}")


def main() -> None:
    with patch("src.agents.covid_agent.predict_covid_risk", side_effect=RuntimeError("prediction boom")):
        with patch(
            "src.agents.covid_agent.generate_medical_rag_answer",
            return_value={
                "status": "ok",
                "answer": "Mock RAG answer survived.",
                "retrieval": {"matches": []},
            },
        ):
            result = run_covid_agent(
                user_message="Use official documents to support the explanation for this patient.",
                patient_features=PATIENT_FEATURES,
                use_generation=True,
            )
            print_result("Prediction failure but RAG still available", result)

    with patch("src.agents.covid_agent.explain_covid_risk", side_effect=RuntimeError("explanation boom")):
        result = run_covid_agent(
            user_message="Explain why this patient received this risk result.",
            patient_features=PATIENT_FEATURES,
            use_generation=False,
        )
        print_result("Explanation failure", result)

    with patch(
        "src.agents.covid_agent.generate_medical_rag_answer",
        return_value={
            "status": "generation_error",
            "error": "ollama timeout",
            "retrieval": {"matches": [{"document": "Snippet", "metadata": {}, "distance": 0.1}]},
        },
    ):
        result = run_covid_agent(
            user_message="Summarize what official sources say about severe COVID risk factors.",
            patient_features=None,
            use_generation=True,
        )
        print_result("Generation failure with retrieval fallback", result)

    with patch(
        "src.agents.covid_agent.retrieve_medical_context",
        side_effect=RuntimeError("retrieval boom"),
    ):
        result = run_covid_agent(
            user_message="What do official sources say about severe COVID risk factors?",
            patient_features=None,
            use_generation=False,
        )
        print_result("Retrieval failure", result)


if __name__ == "__main__":
    main()
