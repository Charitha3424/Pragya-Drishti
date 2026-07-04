"""
Generic data cleaning for PragyaDrishti.
Works on any dataset — no column names hardcoded.
"""
from typing import Any, Dict

import pandas as pd

# Only attempt date parsing on columns whose names suggest they are dates.
# This avoids slow/incorrect parsing of categorical string columns.
_DATE_HINTS = {"date", "time", "month", "year", "period", "week", "day",
               "timestamp", "created", "updated", "dt", "datetime"}


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, Dict[str, Any]]:
    cleaned = df.copy()
    summary: Dict[str, Any] = {
        "filled_missing": {},
        "normalized_dates": [],
        "removed_duplicates": 0,
    }

    # ── Remove duplicates ─────────────────────────────────────────────────
    dupes = int(cleaned.duplicated().sum())
    if dupes:
        cleaned = cleaned.drop_duplicates()
        summary["removed_duplicates"] = dupes

    # ── Per-column cleaning ───────────────────────────────────────────────
    for column in cleaned.columns:
        series = cleaned[column]

        # Numeric: fill missing with median
        if pd.api.types.is_numeric_dtype(series):
            missing = int(series.isna().sum())
            if missing:
                cleaned[column] = series.fillna(series.median())
                summary["filled_missing"][column] = {"strategy": "median", "count": missing}
            continue

        # Already datetime
        if pd.api.types.is_datetime64_any_dtype(series):
            missing = int(series.isna().sum())
            if missing:
                cleaned[column] = series.ffill().bfill()
                summary["filled_missing"][column] = {"strategy": "ffill", "count": missing}
            summary["normalized_dates"].append(column)
            continue

        # String column — only try date parsing if column name hints at dates
        col_lower = column.lower()
        is_date_hint = any(hint in col_lower for hint in _DATE_HINTS)

        if is_date_hint:
            parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True)
            # Accept if ≥70% of non-null values parsed successfully
            non_null = series.notna().sum()
            if non_null > 0 and parsed.notna().sum() / non_null >= 0.7:
                cleaned[column] = parsed
                summary["normalized_dates"].append(column)
                missing = int(cleaned[column].isna().sum())
                if missing:
                    cleaned[column] = cleaned[column].ffill().bfill()
                    summary["filled_missing"][column] = {"strategy": "ffill", "count": missing}
                continue

        # Categorical string: fill missing with mode, strip whitespace
        missing = int(series.isna().sum())
        if missing:
            mode = series.mode(dropna=True)
            fill_value = str(mode.iloc[0]) if not mode.empty else "Unknown"
            cleaned[column] = series.fillna(fill_value)
            summary["filled_missing"][column] = {"strategy": "mode", "count": missing}

        # Strip leading/trailing whitespace
        cleaned[column] = cleaned[column].astype(str).str.strip()

    return cleaned, summary
