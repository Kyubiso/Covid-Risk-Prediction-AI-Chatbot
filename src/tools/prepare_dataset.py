from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.utils.paths import DATA_DIR, KNOWLEDGE_BASE_DIR, ensure_project_directories


RAW_DATASET_PATH = KNOWLEDGE_BASE_DIR / "datasets" / "covid_dataset.csv"
OUTPUT_DATASET_PATH = DATA_DIR / "prepared_covid_dataset.csv"

CONFIRMED_COVID_CODES = {1, 2, 3}
MISSING_VALUE_CODES = {97, 98, 99}

BOOLEAN_COLUMNS = [
    "PNEUMONIA",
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
class PreparationSummary:
    input_rows: int
    confirmed_rows: int
    output_rows: int
    death_positive: int
    hospitalization_positive: int
    intubed_positive: int
    icu_positive: int
    output_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the Mexico COVID dataset for model training."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=RAW_DATASET_PATH,
        help="Path to the raw Kaggle CSV file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_DATASET_PATH,
        help="Path where the prepared CSV file will be saved.",
    )
    parser.add_argument(
        "--exclude-pneumonia",
        action="store_true",
        help="Remove PNEUMONIA from model features for an earlier-risk variant.",
    )
    return parser.parse_args()


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found: {path}")
    return pd.read_csv(path)


def filter_confirmed_covid_cases(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["CLASIFFICATION_FINAL"].isin(CONFIRMED_COVID_CODES)].copy()


def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    df["target_death"] = (df["DATE_DIED"] != "9999-99-99").astype(int)
    df["target_hospitalization"] = (df["PATIENT_TYPE"] == 2).astype(int)
    df["target_intubed"] = (df["INTUBED"] == 1).astype(int)
    df["target_icu"] = (df["ICU"] == 1).astype(int)
    return df


def recode_sex(series: pd.Series) -> pd.Series:
    mapping = {1: 0, 2: 1}
    return series.map(mapping)


def recode_yes_no_unknown(series: pd.Series) -> pd.Series:
    cleaned = series.replace(list(MISSING_VALUE_CODES), pd.NA)
    mapping = {1: 1, 2: 0}
    return cleaned.map(mapping)


def recode_pregnancy(df: pd.DataFrame) -> pd.Series:
    cleaned = df["PREGNANT"].replace(list(MISSING_VALUE_CODES), pd.NA)
    mapped = cleaned.map({1: 1, 2: 0})

    # Pregnancy is not applicable for male patients in this dataset.
    male_mask = df["SEX"] == 2
    mapped.loc[male_mask] = pd.NA
    return mapped


def remove_implausible_ages(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["AGE"].between(0, 110)].copy()


def select_feature_columns(include_pneumonia: bool) -> list[str]:
    feature_columns = [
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
    ]

    if include_pneumonia:
        feature_columns.insert(2, "PNEUMONIA")

    return feature_columns


def prepare_features(df: pd.DataFrame, include_pneumonia: bool) -> pd.DataFrame:
    prepared = df.copy()

    prepared["sex_male"] = recode_sex(prepared["SEX"])
    prepared["pregnant"] = recode_pregnancy(prepared)

    for column in BOOLEAN_COLUMNS:
        prepared[column] = recode_yes_no_unknown(prepared[column])

    if include_pneumonia:
        prepared["PNEUMONIA"] = recode_yes_no_unknown(prepared["PNEUMONIA"])

    feature_columns = select_feature_columns(include_pneumonia=include_pneumonia)
    add_missing_indicator_columns(prepared, feature_columns)
    label_columns = [
        "target_death",
        "target_hospitalization",
        "target_intubed",
        "target_icu",
    ]

    final_feature_columns = feature_columns + [
        f"{column}_missing"
        for column in feature_columns
        if prepared[column].isna().any()
    ]

    return prepared[final_feature_columns + label_columns].copy()


def add_missing_indicator_columns(df: pd.DataFrame, feature_columns: list[str]) -> None:
    for column in feature_columns:
        if df[column].isna().any():
            df[f"{column}_missing"] = df[column].isna().astype(int)


def save_dataset(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def build_summary(
    original_rows: int,
    confirmed_rows: int,
    prepared_df: pd.DataFrame,
    output_path: Path,
) -> PreparationSummary:
    return PreparationSummary(
        input_rows=original_rows,
        confirmed_rows=confirmed_rows,
        output_rows=len(prepared_df),
        death_positive=int(prepared_df["target_death"].sum()),
        hospitalization_positive=int(prepared_df["target_hospitalization"].sum()),
        intubed_positive=int(prepared_df["target_intubed"].sum()),
        icu_positive=int(prepared_df["target_icu"].sum()),
        output_path=output_path,
    )


def print_summary(summary: PreparationSummary) -> None:
    print("Dataset preparation finished")
    print(f"Input rows: {summary.input_rows}")
    print(f"Confirmed COVID rows: {summary.confirmed_rows}")
    print(f"Output rows after cleaning: {summary.output_rows}")
    print(f"Death positives: {summary.death_positive}")
    print(f"Hospitalization positives: {summary.hospitalization_positive}")
    print(f"Intubed positives: {summary.intubed_positive}")
    print(f"ICU positives: {summary.icu_positive}")
    print(f"Saved prepared dataset to: {summary.output_path}")


def main() -> None:
    args = parse_args()
    ensure_project_directories()

    raw_df = load_dataset(args.input)
    original_rows = len(raw_df)

    confirmed_df = filter_confirmed_covid_cases(raw_df)
    confirmed_rows = len(confirmed_df)

    labelled_df = create_targets(confirmed_df)
    cleaned_df = remove_implausible_ages(labelled_df)
    prepared_df = prepare_features(
        cleaned_df,
        include_pneumonia=not args.exclude_pneumonia,
    )

    save_dataset(prepared_df, args.output)

    summary = build_summary(
        original_rows=original_rows,
        confirmed_rows=confirmed_rows,
        prepared_df=prepared_df,
        output_path=args.output,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
