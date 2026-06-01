from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from src.utils.paths import DATA_DIR, TRAINED_MODELS_DIR, ensure_project_directories


PREPARED_DATASET_PATH = DATA_DIR / "prepared_covid_dataset.csv"

TARGET_COLUMN_MAP = {
    "death": "target_death",
    "hospitalization": "target_hospitalization",
    "intubed": "target_intubed",
    "icu": "target_icu",
}


@dataclass(frozen=True)
class TrainingArtifacts:
    model_path: Path
    metrics_path: Path


@dataclass(frozen=True)
class TrainingMetrics:
    target_name: str
    target_column: str
    total_rows: int
    feature_count: int
    train_rows: int
    test_rows: int
    positive_rate_total: float
    positive_rate_train: float
    positive_rate_test: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    classification_report: dict[str, dict[str, float] | float]


DEFAULT_MODEL_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an XGBoost model on the prepared COVID dataset."
    )
    parser.add_argument(
        "--target",
        choices=sorted(TARGET_COLUMN_MAP.keys()),
        required=True,
        help="Training target to predict.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PREPARED_DATASET_PATH,
        help="Path to the prepared CSV dataset.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows used for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed used for reproducibility.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=DEFAULT_MODEL_PARAMS["n_estimators"],
        help="Number of boosting trees.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=DEFAULT_MODEL_PARAMS["max_depth"],
        help="Maximum depth of each tree.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=DEFAULT_MODEL_PARAMS["learning_rate"],
        help="Boosting learning rate.",
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=DEFAULT_MODEL_PARAMS["subsample"],
        help="Row subsampling ratio.",
    )
    parser.add_argument(
        "--colsample-bytree",
        type=float,
        default=DEFAULT_MODEL_PARAMS["colsample_bytree"],
        help="Column subsampling ratio per tree.",
    )
    parser.add_argument(
        "--scale-pos-weight",
        type=float,
        default=1.0,
        help="Positive-class weight for imbalanced targets.",
    )
    return parser.parse_args()


def load_xgboost_classifier():
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:
        raise SystemExit(
            "xgboost is not installed. Install project dependencies first."
        ) from exc
    return XGBClassifier


def load_joblib():
    try:
        import joblib
    except ImportError as exc:
        raise SystemExit(
            "joblib is not installed. Install project dependencies first."
        ) from exc
    return joblib


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Prepared dataset not found: {path}")
    return pd.read_csv(path)


def split_features_and_target(
    df: pd.DataFrame,
    target_column: str,
) -> tuple[pd.DataFrame, pd.Series]:
    target_columns = list(TARGET_COLUMN_MAP.values())
    feature_df = df.drop(columns=target_columns)
    target_series = df[target_column]
    return feature_df, target_series


def build_imputed_splits(
    feature_df: pd.DataFrame,
    target_series: pd.Series,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, SimpleImputer]:
    X_train, X_test, y_train, y_test = train_test_split(
        feature_df,
        target_series,
        test_size=test_size,
        random_state=random_state,
        stratify=target_series,
    )

    imputer = SimpleImputer(strategy="most_frequent")
    X_train_imputed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=feature_df.columns,
        index=X_train.index,
    )
    X_test_imputed = pd.DataFrame(
        imputer.transform(X_test),
        columns=feature_df.columns,
        index=X_test.index,
    )
    return X_train_imputed, X_test_imputed, y_train, y_test, imputer


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_params: dict[str, int | float | str] | None = None,
):
    XGBClassifier = load_xgboost_classifier()
    final_params = DEFAULT_MODEL_PARAMS.copy()
    if model_params:
        final_params.update(model_params)
    model = XGBClassifier(**final_params)
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    target_name: str,
    target_column: str,
) -> TrainingMetrics:
    predictions = model.predict(X_test)

    report = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, predictions)

    return TrainingMetrics(
        target_name=target_name,
        target_column=target_column,
        total_rows=len(X_train) + len(X_test),
        feature_count=X_train.shape[1],
        train_rows=len(X_train),
        test_rows=len(X_test),
        positive_rate_total=round(float(pd.concat([y_train, y_test]).mean()), 6),
        positive_rate_train=round(float(y_train.mean()), 6),
        positive_rate_test=round(float(y_test.mean()), 6),
        accuracy=round(float(accuracy_score(y_test, predictions)), 6),
        precision=round(float(precision_score(y_test, predictions, zero_division=0)), 6),
        recall=round(float(recall_score(y_test, predictions, zero_division=0)), 6),
        f1_score=round(float(f1_score(y_test, predictions, zero_division=0)), 6),
        confusion_matrix=matrix.astype(int).tolist(),
        classification_report=report,
    )


def save_artifacts(
    model,
    imputer: SimpleImputer,
    metrics: TrainingMetrics,
    feature_columns: list[str],
    target_name: str,
) -> TrainingArtifacts:
    joblib = load_joblib()

    model_path = TRAINED_MODELS_DIR / f"{target_name}_xgboost_model.joblib"
    metrics_path = TRAINED_MODELS_DIR / f"{target_name}_metrics.json"

    artifact_payload = {
        "model": model,
        "imputer": imputer,
        "feature_columns": feature_columns,
        "target_name": target_name,
        "target_column": metrics.target_column,
        "feature_encoding": {
            "binary_columns": "0=no, 1=yes",
            "missing_indicator_columns": "1=original_value_was_missing, 0=value_was_present",
        },
    }
    joblib.dump(artifact_payload, model_path)

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(asdict(metrics), file, indent=2)

    return TrainingArtifacts(model_path=model_path, metrics_path=metrics_path)


def print_training_summary(metrics: TrainingMetrics, artifacts: TrainingArtifacts) -> None:
    print("Model training finished")
    print(f"Target: {metrics.target_name}")
    print(f"Target column: {metrics.target_column}")
    print(f"Rows: total={metrics.total_rows}, train={metrics.train_rows}, test={metrics.test_rows}")
    print(f"Feature count: {metrics.feature_count}")
    print(f"Positive class rate: total={metrics.positive_rate_total}")
    print(f"Accuracy: {metrics.accuracy}")
    print(f"Precision: {metrics.precision}")
    print(f"Recall: {metrics.recall}")
    print(f"F1-score: {metrics.f1_score}")
    print(f"Confusion matrix: {metrics.confusion_matrix}")
    print(f"Saved model to: {artifacts.model_path}")
    print(f"Saved metrics to: {artifacts.metrics_path}")


def main() -> None:
    args = parse_args()
    ensure_project_directories()

    target_name = args.target
    target_column = TARGET_COLUMN_MAP[target_name]

    dataset_df = load_dataset(args.input)
    feature_df, target_series = split_features_and_target(dataset_df, target_column)

    X_train, X_test, y_train, y_test, imputer = build_imputed_splits(
        feature_df=feature_df,
        target_series=target_series,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model_params = {
        "n_estimators": args.n_estimators,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "scale_pos_weight": args.scale_pos_weight,
        "random_state": args.random_state,
    }

    model = train_model(X_train, y_train, model_params=model_params)
    metrics = evaluate_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        target_name=target_name,
        target_column=target_column,
    )
    artifacts = save_artifacts(
        model=model,
        imputer=imputer,
        metrics=metrics,
        feature_columns=list(feature_df.columns),
        target_name=target_name,
    )

    print_training_summary(metrics, artifacts)


if __name__ == "__main__":
    main()
