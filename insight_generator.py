from typing import Any, Dict, List

import numpy as np
import pandas as pd

from .dataset_intelligence import infer_structure


def analyse_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    structure = infer_structure(df)
    return {
        "summary": _summary(df, structure.numeric_columns, structure.categorical_columns, structure.datetime_columns),
        "key_findings": _key_findings(df, structure.numeric_columns, structure.categorical_columns),
        "trends": _trends(df, structure.numeric_columns, structure.datetime_columns),
        "anomalies": _anomalies(df, structure.numeric_columns),
        "correlations": _correlations(df, structure.numeric_columns),
        "viz_suggestions": _viz_suggestions(
            structure.numeric_columns, structure.categorical_columns, structure.datetime_columns
        ),
    }


def generate_dataset_insights(df: pd.DataFrame) -> List[str]:
    report = analyse_dataset(df)
    lines: List[str] = []
    lines.extend(report["key_findings"])
    lines.extend(report["trends"])
    lines.extend([entry["message"] for entry in report["anomalies"]])
    lines.extend(report["correlations"])
    return [line for line in lines if line][:8]


def generate_query_insights(
    df: pd.DataFrame,
    intent: str,
    labels: List[str],
    values: List[float],
) -> List[str]:
    if not labels or not values:
        return generate_dataset_insights(df)

    total = sum(values)
    highest_index = int(np.argmax(values))
    lowest_index = int(np.argmin(values))
    average_value = total / len(values)

    insights = [
        f"'{labels[highest_index]}' is the highest at {values[highest_index]:,.2f}.",
        f"'{labels[lowest_index]}' is the lowest at {values[lowest_index]:,.2f}.",
    ]

    if total:
        insights[0] = (
            f"'{labels[highest_index]}' is the highest at {values[highest_index]:,.2f}, "
            f"contributing {values[highest_index] / total * 100:.1f}% of the total."
        )

    if len(values) >= 2 and values[lowest_index] != 0:
        multiplier = values[highest_index] / values[lowest_index]
        insights.append(
            f"'{labels[highest_index]}' is {multiplier:.1f}x larger than '{labels[lowest_index]}'."
        )

    if intent == "trend" and len(values) >= 3:
        first_value = values[0]
        last_value = values[-1]
        if first_value != 0:
            change_pct = ((last_value - first_value) / first_value) * 100
            direction = "increased" if change_pct > 0 else "decreased"
            insights.append(
                f"Values {direction} by {abs(change_pct):.1f}% from {first_value:,.2f} to {last_value:,.2f}."
            )

    if len(values) > 2:
        above_average = sum(1 for value in values if value > average_value)
        insights.append(
            f"{above_average} of {len(values)} categories are above the average value of {average_value:,.2f}."
        )

    return insights[:5]


def _summary(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    datetime_cols: List[str],
) -> Dict[str, Any]:
    column_types: Dict[str, str] = {}
    for column in numeric_cols:
        column_types[column] = "numeric"
    for column in categorical_cols:
        column_types[column] = "categorical"
    for column in datetime_cols:
        column_types[column] = "datetime"

    numeric_stats: Dict[str, Any] = {}
    for column in numeric_cols:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if series.empty:
            continue
        numeric_stats[column] = {
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "std": round(float(series.std()), 4),
            "missing": int(df[column].isna().sum()),
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_types": column_types,
        "numeric_stats": numeric_stats,
        "duplicate_rows": int(df.duplicated().sum()),
        "total_missing": int(df.isna().sum().sum()),
    }


def _key_findings(df: pd.DataFrame, numeric_cols: List[str], categorical_cols: List[str]) -> List[str]:
    findings: List[str] = []

    for column in numeric_cols[:4]:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 2:
            continue
        findings.append(
            f"'{column}' ranges from {series.min():,.2f} to {series.max():,.2f} with a mean of {series.mean():,.2f}."
        )

    for column in categorical_cols[:3]:
        counts = df[column].astype(str).value_counts(dropna=True)
        if counts.empty:
            continue
        findings.append(
            f"In '{column}', '{counts.index[0]}' is the most common category with {int(counts.iloc[0])} records."
        )

    missing_counts = df.isna().sum()
    missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)
    if not missing_counts.empty:
        findings.append(
            f"'{missing_counts.index[0]}' had the most missing values at {int(missing_counts.iloc[0])} rows."
        )

    return findings[:8]


def _trends(df: pd.DataFrame, numeric_cols: List[str], datetime_cols: List[str]) -> List[str]:
    trends: List[str] = []

    if datetime_cols:
        date_column = datetime_cols[0]
        for value_column in numeric_cols[:2]:
            working = df[[date_column, value_column]].dropna().sort_values(date_column)
            if len(working) < 4:
                continue
            first_half = working[value_column].iloc[: len(working) // 2].mean()
            second_half = working[value_column].iloc[len(working) // 2 :].mean()
            if first_half == 0:
                continue
            change_pct = ((second_half - first_half) / first_half) * 100
            direction = "increased" if change_pct > 0 else "decreased"
            trends.append(
                f"'{value_column}' {direction} by {abs(change_pct):.1f}% across the observed time range."
            )

    for column in numeric_cols[:3]:
        series = pd.to_numeric(df[column], errors="coerce").dropna().reset_index(drop=True)
        if len(series) < 6:
            continue
        rolling = series.rolling(max(2, len(series) // 5)).mean().dropna()
        if len(rolling) < 2:
            continue
        slope = rolling.iloc[-1] - rolling.iloc[0]
        if abs(slope) >= max(1.0, abs(series.mean()) * 0.05):
            direction = "upward" if slope > 0 else "downward"
            trends.append(f"'{column}' shows a consistent {direction} movement across the dataset.")

    return trends[:4]


def _anomalies(df: pd.DataFrame, numeric_cols: List[str]) -> List[Dict[str, Any]]:
    anomalies: List[Dict[str, Any]] = []
    for column in numeric_cols:
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        if len(series) < 5:
            continue
        std = series.std()
        if std == 0 or pd.isna(std):
            continue
        z_scores = ((series - series.mean()) / std).abs()
        outliers = series[z_scores > 3]
        if outliers.empty:
            continue
        count = int(outliers.shape[0])
        severity = "high" if count > 5 else "medium" if count > 2 else "low"
        anomalies.append(
            {
                "column": column,
                "count": count,
                "severity": severity,
                "min_outlier": round(float(outliers.min()), 4),
                "max_outlier": round(float(outliers.max()), 4),
                "message": (
                    f"'{column}' contains {count} outlier(s) beyond 3 standard deviations "
                    f"from the mean."
                ),
            }
        )
    return anomalies[:5]


def _correlations(df: pd.DataFrame, numeric_cols: List[str]) -> List[str]:
    if len(numeric_cols) < 2:
        return []

    matrix = df[numeric_cols].corr(numeric_only=True)
    findings: List[str] = []
    for index, left in enumerate(numeric_cols):
        for right in numeric_cols[index + 1 :]:
            correlation = matrix.loc[left, right]
            if pd.isna(correlation) or abs(correlation) < 0.7:
                continue
            direction = "positive" if correlation > 0 else "negative"
            findings.append(
                f"'{left}' and '{right}' have a strong {direction} correlation (r = {correlation:.3f})."
            )
    return findings[:3]


def _viz_suggestions(
    numeric_cols: List[str],
    categorical_cols: List[str],
    datetime_cols: List[str],
) -> List[Dict[str, str]]:
    suggestions: List[Dict[str, str]] = []
    if datetime_cols and numeric_cols:
        suggestions.append(
            {
                "chart": "line",
                "reason": f"Plot '{numeric_cols[0]}' over '{datetime_cols[0]}' to reveal time-based trends.",
            }
        )
    if categorical_cols and numeric_cols:
        suggestions.append(
            {
                "chart": "bar",
                "reason": f"Compare '{numeric_cols[0]}' across '{categorical_cols[0]}' categories.",
            }
        )
    if numeric_cols:
        suggestions.append(
            {
                "chart": "histogram",
                "reason": f"Explore the distribution of '{numeric_cols[0]}' to understand spread and concentration.",
            }
        )
    if len(numeric_cols) >= 2:
        suggestions.append(
            {
                "chart": "scatter",
                "reason": f"Explore the relationship between '{numeric_cols[0]}' and '{numeric_cols[1]}'.",
            }
        )
    return suggestions
