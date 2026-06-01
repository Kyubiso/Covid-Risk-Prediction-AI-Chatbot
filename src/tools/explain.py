from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from src.tools.predict import (
    DEATH_MODEL_PATH,
    HOSPITALIZATION_MODEL_PATH,
    LoadedArtifact,
    build_patient_feature_frame,
    load_artifact,
    predict_covid_risk,
    predict_death_risk,
    predict_hospitalization_risk,
)


def _load_shap():
    try:
        import shap
    except ImportError as exc:
        raise SystemExit(
            "shap is not installed. Install project dependencies first."
        ) from exc
    return shap


@lru_cache(maxsize=2)
def load_explainer(model_path: str):
    shap = _load_shap()
    artifact = load_artifact(model_path)
    return shap.TreeExplainer(artifact.model)


def _prepare_imputed_frame(
    artifact: LoadedArtifact,
    patient_features: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_frame = build_patient_feature_frame(**patient_features)
    ordered = raw_frame.reindex(columns=artifact.feature_columns)
    imputed = pd.DataFrame(
        artifact.imputer.transform(ordered),
        columns=artifact.feature_columns,
        index=ordered.index,
    )
    imputed = imputed.apply(pd.to_numeric, errors="raise")
    return ordered, imputed


def _extract_shap_vector(shap_values: Any) -> list[float]:
    if hasattr(shap_values, "values"):
        values = shap_values.values
    else:
        values = shap_values

    if getattr(values, "ndim", 1) == 3:
        return [float(value) for value in values[0, :, 1]]
    if getattr(values, "ndim", 1) == 2:
        return [float(value) for value in values[0]]
    return [float(value) for value in values]


def _build_feature_contributions(
    feature_columns: list[str],
    feature_values: dict[str, Any],
    shap_vector: list[float],
) -> list[dict[str, Any]]:
    contributions = []
    for feature_name, shap_value in zip(feature_columns, shap_vector, strict=True):
        contributions.append(
            {
                "feature": feature_name,
                "value": feature_values.get(feature_name),
                "shap_value": round(float(shap_value), 6),
                "impact_direction": (
                    "increase_risk" if shap_value > 0 else "decrease_risk" if shap_value < 0 else "neutral"
                ),
                "abs_impact": round(abs(float(shap_value)), 6),
            }
        )

    contributions.sort(key=lambda item: item["abs_impact"], reverse=True)
    return contributions


def _build_human_summary(
    target_label: str,
    probability: float,
    top_contributions: list[dict[str, Any]],
) -> str:
    visible_items = [
        item for item in top_contributions if not str(item["feature"]).endswith("_missing")
    ]
    top_items = visible_items[:3]
    if not top_items:
        return (
            f"The estimated {target_label} risk is {probability:.1%}. "
            "No feature explanation is available."
        )

    phrases = []
    for item in top_items:
        shap_value = float(item["shap_value"])
        direction = "increased" if item["impact_direction"] == "increase_risk" else "reduced"
        phrases.append(
            f"{item['feature']} {direction} the model score by {shap_value:+.2f}"
        )

    joined = "; ".join(phrases)
    return (
        f"The estimated {target_label} risk is {probability:.1%}. "
        f"The strongest feature effects were: {joined}."
    )


def _explain_with_model(
    model_path: str,
    target_label: str,
    predictor,
    **patient_features: Any,
) -> dict[str, Any]:
    artifact = load_artifact(model_path)
    explainer = load_explainer(model_path)

    prediction_result = predictor(**patient_features)
    ordered_frame, imputed_frame = _prepare_imputed_frame(artifact, patient_features)

    shap_values = explainer.shap_values(imputed_frame)
    shap_vector = _extract_shap_vector(shap_values)
    feature_values = ordered_frame.iloc[0].to_dict()
    contributions = _build_feature_contributions(
        feature_columns=artifact.feature_columns,
        feature_values=feature_values,
        shap_vector=shap_vector,
    )
    visible_contributions = [
        item for item in contributions if not str(item["feature"]).endswith("_missing")
    ]

    human_summary = _build_human_summary(
        target_label=target_label,
        probability=prediction_result["probability"],
        top_contributions=contributions,
    )

    return {
        "target_name": prediction_result["target_name"],
        "target_column": prediction_result["target_column"],
        "prediction": prediction_result["prediction"],
        "probability": prediction_result["probability"],
        "top_feature_contributions": contributions[:10],
        "top_visible_feature_contributions": visible_contributions[:10],
        "human_summary": human_summary,
    }


def explain_death_risk(**patient_features: Any) -> dict[str, Any]:
    return _explain_with_model(
        str(DEATH_MODEL_PATH),
        "death",
        predict_death_risk,
        **patient_features,
    )


def explain_hospitalization_risk(**patient_features: Any) -> dict[str, Any]:
    return _explain_with_model(
        str(HOSPITALIZATION_MODEL_PATH),
        "hospitalization",
        predict_hospitalization_risk,
        **patient_features,
    )


def explain_covid_risk(**patient_features: Any) -> dict[str, Any]:
    prediction_summary = predict_covid_risk(**patient_features)
    death_explanation = explain_death_risk(**patient_features)
    hospitalization_explanation = explain_hospitalization_risk(**patient_features)

    return {
        "status": "ok",
        "prediction_summary": prediction_summary,
        "death_explanation": death_explanation,
        "hospitalization_explanation": hospitalization_explanation,
        "disclaimer": (
            "This system is an educational decision-support prototype. "
            "It does not provide medical advice, diagnosis, or treatment recommendations."
        ),
    }
