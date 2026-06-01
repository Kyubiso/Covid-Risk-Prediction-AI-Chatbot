from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pandas as pd

from src.utils.paths import TRAINED_MODELS_DIR


DEATH_MODEL_PATH = TRAINED_MODELS_DIR / "death_xgboost_model.joblib"
HOSPITALIZATION_MODEL_PATH = TRAINED_MODELS_DIR / "hospitalization_xgboost_model.joblib"

MISSING_SENTINELS = {None, 97, 98, 99, "unknown", "Unknown", "UNKNOWN", ""}

RAW_FEATURE_ORDER = [
    "sex_male",
    "AGE",
    "PNEUMONIA",
    "pregnant",
    "DIABETES",
    "COPD",
    "ASTHMA",
    "INMSUPR",
    "HIPERTENSION",
    "OTHER_DISEASE",
    "CARDIOVASCULAR",
    "OBESITY",
    "RENAL_CHRONIC",
    "TOBACCO",
]


@dataclass(frozen=True)
class LoadedArtifact:
    model: Any
    imputer: Any
    feature_columns: list[str]
    target_name: str
    target_column: str


def _load_joblib():
    try:
        import joblib
    except ImportError as exc:
        raise SystemExit(
            "joblib is not installed. Install project dependencies first."
        ) from exc
    return joblib


@lru_cache(maxsize=2)
def load_artifact(model_path: str) -> LoadedArtifact:
    joblib = _load_joblib()
    payload = joblib.load(model_path)
    return LoadedArtifact(
        model=payload["model"],
        imputer=payload["imputer"],
        feature_columns=list(payload["feature_columns"]),
        target_name=payload["target_name"],
        target_column=payload["target_column"],
    )


def _is_missing(value: Any) -> bool:
    return value in MISSING_SENTINELS


def _normalize_binary_feature(value: Any) -> float | None:
    if _is_missing(value):
        return None
    if value in {1, True, "1", "yes", "Yes", "YES", "true", "True"}:
        return 1.0
    if value in {0, False, "0", "no", "No", "NO", "false", "False", 2}:
        return 0.0
    raise ValueError(
        "Binary feature values must be yes/no style values, 1/0, or missing."
    )


def _normalize_sex_male(value: Any) -> float:
    if value in {1, True, "1", "male", "Male", "MALE", "m", "M"}:
        return 1.0
    if value in {0, False, "0", "female", "Female", "FEMALE", "f", "F"}:
        return 0.0
    raise ValueError("SEX must be provided as male/female or 1/0.")


def build_patient_feature_frame(
    *,
    sex_male: Any,
    age: Any,
    pneumonia: Any = None,
    pregnant: Any = None,
    diabetes: Any = None,
    copd: Any = None,
    asthma: Any = None,
    inmsupr: Any = None,
    hipertension: Any = None,
    other_disease: Any = None,
    cardiovascular: Any = None,
    obesity: Any = None,
    renal_chronic: Any = None,
    tobacco: Any = None,
) -> pd.DataFrame:
    raw_values = {
        "sex_male": _normalize_sex_male(sex_male),
        "AGE": float(age),
        "PNEUMONIA": _normalize_binary_feature(pneumonia),
        "pregnant": _normalize_binary_feature(pregnant),
        "DIABETES": _normalize_binary_feature(diabetes),
        "COPD": _normalize_binary_feature(copd),
        "ASTHMA": _normalize_binary_feature(asthma),
        "INMSUPR": _normalize_binary_feature(inmsupr),
        "HIPERTENSION": _normalize_binary_feature(hipertension),
        "OTHER_DISEASE": _normalize_binary_feature(other_disease),
        "CARDIOVASCULAR": _normalize_binary_feature(cardiovascular),
        "OBESITY": _normalize_binary_feature(obesity),
        "RENAL_CHRONIC": _normalize_binary_feature(renal_chronic),
        "TOBACCO": _normalize_binary_feature(tobacco),
    }

    feature_row: dict[str, float | int | None] = {}
    for feature_name in RAW_FEATURE_ORDER:
        feature_row[feature_name] = raw_values[feature_name]
        if feature_name not in {"sex_male", "AGE"}:
            feature_row[f"{feature_name}_missing"] = int(raw_values[feature_name] is None)

    return pd.DataFrame([feature_row])


def _predict_with_artifact(artifact: LoadedArtifact, feature_frame: pd.DataFrame) -> dict[str, object]:
    ordered = feature_frame.reindex(columns=artifact.feature_columns)
    imputed = pd.DataFrame(
        artifact.imputer.transform(ordered),
        columns=artifact.feature_columns,
        index=ordered.index,
    )
    imputed = imputed.apply(pd.to_numeric, errors="raise")

    prediction = int(artifact.model.predict(imputed)[0])
    probability = float(artifact.model.predict_proba(imputed)[0][1])

    return {
        "target_name": artifact.target_name,
        "target_column": artifact.target_column,
        "prediction": prediction,
        "probability": round(probability, 6),
        "feature_values": ordered.iloc[0].to_dict(),
    }


def predict_death_risk(**patient_features: Any) -> dict[str, object]:
    artifact = load_artifact(str(DEATH_MODEL_PATH))
    frame = build_patient_feature_frame(**patient_features)
    return _predict_with_artifact(artifact, frame)


def predict_hospitalization_risk(**patient_features: Any) -> dict[str, object]:
    artifact = load_artifact(str(HOSPITALIZATION_MODEL_PATH))
    frame = build_patient_feature_frame(**patient_features)
    return _predict_with_artifact(artifact, frame)


def predict_covid_risk(**patient_features: Any) -> dict[str, object]:
    death_result = predict_death_risk(**patient_features)
    hospitalization_result = predict_hospitalization_risk(**patient_features)
    return {
        "status": "ok",
        "death_risk": death_result,
        "hospitalization_risk": hospitalization_result,
        "disclaimer": (
            "This system is an educational decision-support prototype. "
            "It does not provide medical advice, diagnosis, or treatment recommendations."
        ),
    }
