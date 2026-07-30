
from typing import Any

import pandas as pd

from typing import ClassVar 
REQUIRED_COLUMNS: ClassVar[list[str]] = [
    "Principal",
    "terms",
    "past_due_days",
    "age",
    "education",
    "Gender",
    "loan_duration",
    "days_to_pay",
]


def check_empty(df: pd.DataFrame) -> dict[str, Any]:
    """
    Check if the DataFrame is empty.
    """
    return {
        "passed": not df.empty,
        "rows": len(df),
        "columns": len(df.columns),
    }


def check_required_columns(df: pd.DataFrame) -> dict[str, Any]:
    """
    Check that all required columns exist.
    """
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in df.columns
    ]

    return {
        "passed": len(missing_columns) == 0,
        "missing_columns": missing_columns,
    }


def check_missing_values(df: pd.DataFrame) -> dict[str, Any]:
    """
    Count missing values in each column.
    """
    missing = df.isnull().sum()

    missing = missing[missing > 0]

    return {
        "passed": len(missing) == 0,
        "missing_values": missing.to_dict(),
    }


def check_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """
    Count duplicate rows.
    """
    duplicates = int(df.duplicated().sum())

    return {
        "passed": duplicates == 0,
        "duplicate_rows": duplicates,
    }


def check_dtypes(df: pd.DataFrame) -> dict[str, Any]:
    """
    Return the data types of every column.
    """
    return {
        "passed": True,
        "dtypes": df.dtypes.astype(str).to_dict(),
    }


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Run all validation checks and return a report.
    """
    report = {
        "empty": check_empty(df),
        "required_columns": check_required_columns(df),
        "missing_values": check_missing_values(df),
        "duplicates": check_duplicates(df),
        "dtypes": check_dtypes(df),
    }

    report["passed"] = all(
        [
            report["empty"]["passed"],
            report["required_columns"]["passed"],
            report["missing_values"]["passed"],
            report["duplicates"]["passed"],
        ]
    )

    return report


def print_validation_report(report: dict[str, Any]) -> None:
    """
    Print a formatted validation report.
    """
    print("\n========== DATA VALIDATION REPORT ==========")

    print(f"\nDataset Empty: {not report['empty']['passed']}")
    print(f"Rows: {report['empty']['rows']}")
    print(f"Columns: {report['empty']['columns']}")

    print("\nRequired Columns:")
    if report["required_columns"]["passed"]:
        print("✔ All required columns are present.")
    else:
        print("✘ Missing columns:")
        for column in report["required_columns"]["missing_columns"]:
            print(f"  - {column}")

    print("\nMissing Values:")
    if report["missing_values"]["passed"]:
        print("✔ No missing values.")
    else:
        for column, count in report["missing_values"]["missing_values"].items():
            print(f"  {column}: {count}")

    print("\nDuplicate Rows:")
    print(report["duplicates"]["duplicate_rows"])

    print("\nOverall Validation:")
    print("✔ PASSED" if report["passed"] else "✘ FAILED")

    print("============================================")
