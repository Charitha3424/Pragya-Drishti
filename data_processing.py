from pathlib import Path
from typing import Dict, List

import pandas as pd

from ..models.schemas import DatasetProfile


def build_profile(df: pd.DataFrame, file_name: str) -> DatasetProfile:
    datetime_columns = _detect_datetime_columns(df)
    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = [
        column
        for column in df.columns
        if column not in numeric_columns and column not in datetime_columns
    ]

    return DatasetProfile(
        file_name=Path(file_name).name,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        datetime_columns=datetime_columns,
        missing_values={column: int(df[column].isna().sum()) for column in df.columns},
        duplicate_rows=int(df.duplicated().sum()),
        sample_rows=_records(df.head(5)),
    )


def _detect_datetime_columns(df: pd.DataFrame) -> List[str]:
    detected: List[str] = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            detected.append(column)
            continue

        parsed = pd.to_datetime(series, errors="coerce")
        if parsed.notna().sum() >= max(3, len(series) // 2):
            detected.append(column)
    return detected


def _records(df: pd.DataFrame) -> List[Dict[str, object]]:
    safe_df = df.copy()
    for column in safe_df.columns:
        if pd.api.types.is_datetime64_any_dtype(safe_df[column]):
            safe_df[column] = safe_df[column].astype(str)
    return safe_df.to_dict(orient="records")
