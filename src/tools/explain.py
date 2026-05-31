from __future__ import annotations


def explain_covid_risk(**_: object) -> dict[str, object]:
    return {
        "status": "not_implemented",
        "message": (
            "SHAP explanation logic is not implemented yet. Add trained tree-based "
            "models and a SHAP explainer first."
        ),
    }
