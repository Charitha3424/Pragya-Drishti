from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd


IDENTIFIER_SUFFIXES = {"id", "uuid", "key", "email", "phone", "serial", "index"}


@dataclass
class DatasetStructure:
    numeric_columns: List[str]
    categorical_columns: List[str]
    datetime_columns: List[str]


_DATE_HINTS = {"date", "time", "month", "year", "period", "week", "day",
               "timestamp", "created", "updated", "dt", "datetime"}


def normalize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    normalized = df.copy()
    for column in normalized.columns:
        series = normalized[column]
        if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_numeric_dtype(series):
            continue
        # Only attempt date parsing if the column name hints at dates
        col_lower = column.lower()
        if not any(hint in col_lower for hint in _DATE_HINTS):
            continue
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        non_null = series.notna().sum()
        if non_null > 0 and parsed.notna().sum() / non_null >= 0.7:
            normalized[column] = parsed
    return normalized


def infer_structure(df: pd.DataFrame) -> DatasetStructure:
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    datetime_columns = [column for column in df.columns if pd.api.types.is_datetime64_any_dtype(df[column])]
    categorical_columns = []

    row_count = max(len(df), 1)
    for column in df.columns:
        if column in numeric_columns or column in datetime_columns:
            continue
        if is_identifier(column):
            continue

        unique_count = df[column].nunique(dropna=True)
        unique_ratio = unique_count / row_count
        if unique_ratio > 0.9 and unique_count > 20:
            continue
        categorical_columns.append(column)

    return DatasetStructure(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
    )


def safe_sample_rows(df: pd.DataFrame, limit: int = 8) -> List[Dict[str, Any]]:
    sample = df.head(limit).copy()
    for column in sample.columns:
        if pd.api.types.is_datetime64_any_dtype(sample[column]):
            sample[column] = sample[column].astype(str)
    return sample.to_dict(orient="records")


def is_identifier(column: str) -> bool:
    lowered = column.lower().strip()
    return any(
        lowered == suffix or lowered.endswith(f"_{suffix}") or lowered.endswith(f" {suffix}")
        for suffix in IDENTIFIER_SUFFIXES
    )


def match_column(query: str, columns: List[str], allowed: Optional[List[str]] = None) -> str:
    searchable = allowed if allowed is not None else columns
    lowered = query.lower()

    exact = next((column for column in searchable if column.lower() in lowered), "")
    if exact:
        return exact

    words = [word for word in lowered.replace("_", " ").split() if len(word) > 2]
    for column in searchable:
        column_lower = column.lower()
        if any(word in column_lower for word in words):
            return column

    return ""
