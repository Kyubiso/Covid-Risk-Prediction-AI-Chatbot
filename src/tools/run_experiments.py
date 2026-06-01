from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd

from src.tools.train_model import (
    DEFAULT_MODEL_PARAMS,
    PREPARED_DATASET_PATH,
    TARGET_COLUMN_MAP,
    build_imputed_splits,
    evaluate_model,
    load_dataset,
    split_features_and_target,
    train_model,
)
from src.utils.paths import TRAINED_MODELS_DIR, ensure_project_directories


EXPERIMENT_RESULTS_DIR = TRAINED_MODELS_DIR / "experiment_results"


@dataclass(frozen=True)
class ExperimentDefinition:
    feature_set_name: str
    feature_columns: list[str]
    param_set_name: str
    model_params: dict[str, int | float | str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple feature and parameter experiments for one target."
    )
    parser.add_argument(
        "--target",
        choices=sorted(TARGET_COLUMN_MAP.keys()),
        required=True,
        help="Target to evaluate across experiment variants.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PREPARED_DATASET_PATH,
        help="Path to the prepared CSV dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom path for the CSV experiment report.",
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
        "--feature-mode",
        choices=["full", "focused"],
        default="focused",
        help="Use either a smaller curated set of feature groups or a broader comparison.",
    )
    return parser.parse_args()


def build_feature_sets(columns: list[str], feature_mode: str) -> dict[str, list[str]]:
    core_without_missing = [column for column in columns if not column.endswith("_missing")]
    core_without_pneumonia = [column for column in core_without_missing if column != "PNEUMONIA"]
    no_missing_flags = [column for column in columns if not column.endswith("_missing")]
    no_pneumonia_no_missing = [
        column for column in columns if column != "PNEUMONIA" and not column.endswith("_missing")
    ]
    demographics_and_comorbidities = [
        column
        for column in columns
        if column
        in {
            "sex_male",
            "AGE",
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
        }
    ]
    demographics_comorbidities_with_missing = demographics_and_comorbidities + [
        column
        for column in columns
        if column.endswith("_missing") and column.replace("_missing", "") in demographics_and_comorbidities
    ]

    focused_sets = {
        "all_features": columns,
        "core_clinical": core_without_missing,
        "no_pneumonia": [column for column in columns if column != "PNEUMONIA" and column != "PNEUMONIA_missing"],
        "demographics_comorbidities_with_missing": demographics_comorbidities_with_missing,
    }

    if feature_mode == "focused":
        return focused_sets

    return {
        "all_features": columns,
        "no_missing_flags": no_missing_flags,
        "no_pneumonia": core_without_pneumonia,
        "no_pneumonia_no_missing": no_pneumonia_no_missing,
        "core_clinical": core_without_missing,
        "demographics_comorbidities": demographics_and_comorbidities,
        "demographics_comorbidities_with_missing": demographics_comorbidities_with_missing,
    }


def build_model_param_sets(target_name: str, positive_rate: float) -> dict[str, dict[str, int | float | str]]:
    scale_pos_weight = round((1 - positive_rate) / positive_rate, 4)
    depth_values = [3, 5, 7]
    estimator_values = [100, 200, 400]
    learning_rate_values = [0.03, 0.05, 0.1]
    subsample_values = [0.8]
    colsample_values = [0.8]
    scale_values = [1.0, scale_pos_weight]

    param_sets: dict[str, dict[str, int | float | str]] = {}
    for max_depth, n_estimators, learning_rate, subsample, colsample_bytree, scale_pos_weight_value in product(
        depth_values,
        estimator_values,
        learning_rate_values,
        subsample_values,
        colsample_values,
        scale_values,
    ):
        name = (
            f"depth_{max_depth}"
            f"__estimators_{n_estimators}"
            f"__lr_{str(learning_rate).replace('.', '_')}"
            f"__spw_{str(scale_pos_weight_value).replace('.', '_')}"
        )
        param_sets[name] = {
            **DEFAULT_MODEL_PARAMS,
            "max_depth": max_depth,
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "scale_pos_weight": scale_pos_weight_value,
        }

    return param_sets


def build_experiments(
    feature_sets: dict[str, list[str]],
    model_param_sets: dict[str, dict[str, int | float | str]],
) -> list[ExperimentDefinition]:
    experiments: list[ExperimentDefinition] = []
    for feature_set_name, feature_columns in feature_sets.items():
        for param_set_name, params in model_param_sets.items():
            experiments.append(
                ExperimentDefinition(
                    feature_set_name=feature_set_name,
                    feature_columns=feature_columns,
                    param_set_name=param_set_name,
                    model_params=params,
                )
            )
    return experiments


def run_experiment(
    dataset_df: pd.DataFrame,
    target_name: str,
    target_column: str,
    feature_columns: list[str],
    model_params: dict[str, int | float | str],
    test_size: float,
    random_state: int,
) -> dict[str, object]:
    feature_df = dataset_df[feature_columns].copy()
    target_series = dataset_df[target_column].copy()

    X_train, X_test, y_train, y_test, _imputer = build_imputed_splits(
        feature_df=feature_df,
        target_series=target_series,
        test_size=test_size,
        random_state=random_state,
    )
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

    result = {
        "target": target_name,
        "target_column": target_column,
        "feature_set": ",".join(feature_columns),
        "feature_count": len(feature_columns),
        "n_estimators": model_params.get("n_estimators"),
        "max_depth": model_params.get("max_depth"),
        "learning_rate": model_params.get("learning_rate"),
        "subsample": model_params.get("subsample"),
        "colsample_bytree": model_params.get("colsample_bytree"),
        "scale_pos_weight": model_params.get("scale_pos_weight", 1.0),
        "accuracy": metrics.accuracy,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1_score": metrics.f1_score,
        "tn": metrics.confusion_matrix[0][0],
        "fp": metrics.confusion_matrix[0][1],
        "fn": metrics.confusion_matrix[1][0],
        "tp": metrics.confusion_matrix[1][1],
    }
    return result


def save_results(rows: list[dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)


def main() -> None:
    args = parse_args()
    ensure_project_directories()

    target_name = args.target
    target_column = TARGET_COLUMN_MAP[target_name]
    output_path = args.output or (EXPERIMENT_RESULTS_DIR / f"{target_name}_experiment_results.csv")

    dataset_df = load_dataset(args.input)
    all_feature_df, target_series = split_features_and_target(dataset_df, target_column)
    all_columns = list(all_feature_df.columns)

    feature_sets = build_feature_sets(all_columns, args.feature_mode)
    model_param_sets = build_model_param_sets(
        target_name=target_name,
        positive_rate=float(target_series.mean()),
    )
    experiments = build_experiments(feature_sets, model_param_sets)

    rows: list[dict[str, object]] = []
    for experiment in experiments:
        row = run_experiment(
            dataset_df=dataset_df,
            target_name=target_name,
            target_column=target_column,
            feature_columns=experiment.feature_columns,
            model_params=experiment.model_params,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        row["feature_set_name"] = experiment.feature_set_name
        row["param_set_name"] = experiment.param_set_name
        row["experiment_name"] = f"{experiment.feature_set_name}__{experiment.param_set_name}"
        rows.append(row)
        print(
            f"Completed {experiment.feature_set_name} / {experiment.param_set_name}: "
            f"recall={row['recall']} precision={row['precision']} f1={row['f1_score']}"
        )

    save_results(rows, output_path)
    print(f"Saved experiment results to: {output_path}")


if __name__ == "__main__":
    main()
