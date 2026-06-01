from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from src.utils.paths import DOCS_DIR, TRAINED_MODELS_DIR, ensure_project_directories


INPUT_FILES = {
    "death": TRAINED_MODELS_DIR / "experiment_results" / "death_experiment_results.csv",
    "hospitalization": TRAINED_MODELS_DIR
    / "experiment_results"
    / "hospitalization_experiment_results.csv",
}

OUTPUT_PATH = DOCS_DIR / "experiment_top10_charts.xlsx"


def load_results() -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for target, path in INPUT_FILES.items():
        if not path.exists():
            raise FileNotFoundError(f"Experiment results not found: {path}")
        df = pd.read_csv(path)
        df["parameter_label"] = (
            df["feature_set_name"].astype(str) + " | " + df["param_set_name"].astype(str)
        )
        frames[target] = df
    return frames


def top_rows(df: pd.DataFrame, metric: str, ascending: bool) -> pd.DataFrame:
    ranked = df.sort_values(
        by=[metric, "f1_score", "recall", "precision"],
        ascending=[ascending, False, False, False],
    ).head(10)
    return ranked.reset_index(drop=True)


def write_dataframe(sheet, df: pd.DataFrame, title: str) -> None:
    sheet["A1"] = title
    sheet["A1"].font = Font(bold=True, size=14)
    sheet["A2"] = "Sorted top 10 experiment variants"
    sheet["A2"].font = Font(italic=True, size=10)

    headers = [
        "Rank",
        "Parameter Label",
        "Feature Set",
        "Parameter Set",
        "Feature Count",
        "Estimators",
        "Max Depth",
        "Learning Rate",
        "Scale Pos Weight",
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "FN",
    ]
    start_row = 4
    for col_idx, header in enumerate(headers, start=1):
        cell = sheet.cell(row=start_row, column=col_idx, value=header)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E78")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for index, row in df.iterrows():
        values = [
            index + 1,
            row["parameter_label"],
            row["feature_set_name"],
            row["param_set_name"],
            row["feature_count"],
            row["n_estimators"],
            row["max_depth"],
            row["learning_rate"],
            row["scale_pos_weight"],
            row["accuracy"],
            row["precision"],
            row["recall"],
            row["f1_score"],
            row["fn"],
        ]
        for col_idx, value in enumerate(values, start=1):
            cell = sheet.cell(row=start_row + 1 + index, column=col_idx, value=value)
            if col_idx in {10, 11, 12, 13}:
                cell.number_format = "0.0000"
            if col_idx == 9:
                cell.number_format = "0.0000"
            cell.alignment = Alignment(vertical="top", wrap_text=True)

    widths = {
        1: 8,
        2: 38,
        3: 26,
        4: 34,
        5: 12,
        6: 12,
        7: 12,
        8: 14,
        9: 16,
        10: 12,
        11: 12,
        12: 12,
        13: 12,
        14: 10,
    }
    for col_idx, width in widths.items():
        sheet.column_dimensions[get_column_letter(col_idx)].width = width

    sheet.freeze_panes = "A5"


def add_chart(sheet, metric_col: int, title: str, y_axis_title: str) -> None:
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = title
    chart.y_axis.title = y_axis_title
    chart.x_axis.title = "Parameter Variant"
    chart.height = 9
    chart.width = 18

    data = Reference(sheet, min_col=metric_col, min_row=4, max_row=14)
    categories = Reference(sheet, min_col=2, min_row=5, max_row=14)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.legend = None
    sheet.add_chart(chart, "P4")


def build_summary_sheet(workbook: Workbook, frames: dict[str, pd.DataFrame]) -> None:
    sheet = workbook.active
    sheet.title = "Summary"
    sheet["A1"] = "Experiment Top 10 Summary"
    sheet["A1"].font = Font(bold=True, size=16)
    sheet["A3"] = "Workbook contents"
    sheet["A3"].font = Font(bold=True)
    sheet["A4"] = "Death Recall Top10"
    sheet["A5"] = "Death F1 Top10"
    sheet["A6"] = "Death FN Top10"
    sheet["A7"] = "Hosp Recall Top10"
    sheet["A8"] = "Hosp F1 Top10"
    sheet["A9"] = "Hosp FN Top10"

    sheet["C3"] = "Source file"
    sheet["C3"].font = Font(bold=True)
    sheet["C4"] = str(INPUT_FILES["death"])
    sheet["C5"] = str(INPUT_FILES["hospitalization"])

    sheet["E3"] = "Rows in source"
    sheet["E3"].font = Font(bold=True)
    sheet["E4"] = len(frames["death"])
    sheet["E5"] = len(frames["hospitalization"])

    sheet["A11"] = "How to read the charts"
    sheet["A11"].font = Font(bold=True)
    sheet["A12"] = "Recall and F1 charts show the 10 best experiments by that metric."
    sheet["A13"] = "FN charts show the 10 experiments with the lowest false negatives."
    sheet["A14"] = "Parameter Label combines feature set and parameter configuration."

    sheet.column_dimensions["A"].width = 34
    sheet.column_dimensions["C"].width = 80
    sheet.column_dimensions["E"].width = 16


def build_workbook() -> Path:
    ensure_project_directories()
    frames = load_results()
    workbook = Workbook()
    build_summary_sheet(workbook, frames)

    sheet_specs = [
        ("death", "recall", False, "Death Recall Top10", 12, "Recall"),
        ("death", "f1_score", False, "Death F1 Top10", 13, "F1 Score"),
        ("death", "fn", True, "Death FN Top10", 14, "False Negatives"),
        ("hospitalization", "recall", False, "Hosp Recall Top10", 12, "Recall"),
        ("hospitalization", "f1_score", False, "Hosp F1 Top10", 13, "F1 Score"),
        ("hospitalization", "fn", True, "Hosp FN Top10", 14, "False Negatives"),
    ]

    for target, metric, ascending, title, metric_col, axis_title in sheet_specs:
        sheet = workbook.create_sheet(title=title)
        ranked_df = top_rows(frames[target], metric=metric, ascending=ascending)
        write_dataframe(sheet, ranked_df, title)
        add_chart(sheet, metric_col=metric_col, title=title, y_axis_title=axis_title)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(OUTPUT_PATH)
    return OUTPUT_PATH


def main() -> None:
    output_path = build_workbook()
    print(f"Saved workbook to: {output_path}")


if __name__ == "__main__":
    main()
