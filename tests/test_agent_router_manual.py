from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.covid_agent import run_covid_agent


def main() -> None:
    patient_features = {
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

    scenarios = [
        {
            "label": "Patient prediction",
            "expected_route": "patient_prediction",
            "user_message": "Please predict this patient's COVID risk.",
            "patient_features": patient_features,
            "use_generation": False,
        },
        {
            "label": "Patient explanation",
            "expected_route": "patient_explanation",
            "user_message": "Explain why this patient received this risk result.",
            "patient_features": patient_features,
            "use_generation": False,
        },
        {
            "label": "Patient full context",
            "expected_route": "patient_retrieval_context",
            "user_message": "Use official documents to support the explanation for this patient.",
            "patient_features": patient_features,
            "use_generation": False,
        },
        {
            "label": "Knowledge-only retrieval",
            "expected_route": "retrieval_only",
            "user_message": "What do official sources say about severe COVID risk factors?",
            "patient_features": None,
            "use_generation": False,
        },
        {
            "label": "Knowledge-only RAG answer",
            "expected_route": "rag_answer",
            "user_message": "Summarize what official sources say about severe COVID risk factors.",
            "patient_features": None,
            "use_generation": True,
        },
    ]

    for scenario in scenarios:
        result = run_covid_agent(
            user_message=scenario["user_message"],
            patient_features=scenario["patient_features"],
            use_generation=scenario["use_generation"],
            top_k=3,
        )
        print("=" * 100)
        print(scenario["label"])
        print(f"EXPECTED SCENARIO: {scenario['expected_route']}")
        print(f"SELECTED SCENARIO: {result['route']}")
        print(f"ROUTE MATCH: {result['route'] == scenario['expected_route']}")
        print(f"SUMMARY: {result['decision_summary']}")
        print(f"USED PATIENT FEATURES: {result['used_patient_features']}")
        print(f"STATUS: {result['status']}")
        print(f"KEYS: {sorted(result.keys())}")


if __name__ == "__main__":
    main()
