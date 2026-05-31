from __future__ import annotations


def predict_covid_risk(**_: object) -> dict[str, object]:
    return {
        "status": "not_implemented",
        "message": (
            "Prediction logic is not implemented yet. Train and load the COVID risk "
            "models before using this function."
        ),
    }
