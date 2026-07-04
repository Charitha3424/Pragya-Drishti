from __future__ import annotations

from typing import List, Optional

import pandas as pd

from ..models.schemas import VisualizationSpec
from .dataset_intelligence import infer_structure, normalize_dataset
from .insight_generator import generate_query_insights
from .nlp_engine import auto_intent_from_structure


MAX_CATEGORIES = 20


def build_visualization(
    df: pd.DataFrame,
    intent: str,
    chart_type: str,
    focus_column: str = "",
    aggregation: str = "count",
    group_column: str = "",
) -> VisualizationSpec:
    prepared = normalize_dataset(df)
    structure = infer_structure(prepared)
    numeric_cols = structure.numeric_columns
    categorical_cols = structure.categorical_columns
    datetime_cols = structure.datetime_columns

    if intent == "summary" and not focus_column and not group_column:
        auto = auto_intent_from_structure(numeric_cols, categorical_cols, datetime_cols)
        intent = auto["intent"]
        chart_type = auto["chart_type"]
        focus_column = auto["focus_column"]
        group_column = auto["group_column"]
        aggregation = auto["aggregation"]

    if intent == "pass_fail":
        visualization = _build_pass_fail(prepared, categorical_cols, numeric_cols, focus_column)
        if visualization:
            return visualization
        intent = "comparison"

    if intent == "grade_dist":
        visualization = _build_grade_dist(prepared, categorical_cols, focus_column)
        if visualization:
            return visualization
        intent = "comparison"

    if intent == "boxplot":
        visualization = _build_boxplot(prepared, numeric_cols, focus_column)
        if visualization:
            return visualization

    if intent == "histogram":
        visualization = _build_distribution(prepared, numeric_cols, categorical_cols, focus_column)
        if visualization:
            return visualization

    if intent in {"trend", "prediction"}:
        visualization = _build_trend(prepared, datetime_cols, numeric_cols, focus_column, aggregation)
        if visualization:
            return visualization
        intent = "comparison"

    if intent == "relationship":
        visualization = _build_scatter(prepared, numeric_cols, focus_column, group_column)
        if visualization:
            return visualization

    if intent == "distribution":
        visualization = _build_distribution(prepared, numeric_cols, categorical_cols, focus_column)
        if visualization:
            return visualization

    visualization = _build_comparison(prepared, numeric_cols, categorical_cols, focus_column, group_column, aggregation)
    if visualization:
        return visualization

    if numeric_cols:
        fallback_distribution = _build_distribution(prepared, numeric_cols, categorical_cols, numeric_cols[0])
        if fallback_distribution:
            return fallback_distribution

    return VisualizationSpec(
        chart_type=chart_type or "bar",
        x_axis=None,
        y_axis=None,
        aggregation="count",
        title="No visualization available",
        reasoning="Upload a dataset with at least one usable numeric, categorical, or datetime column.",
        data_preview=[],
        insight="",
        insights=[],
        top_percentage=0.0,
    )


def _build_trend(
    df: pd.DataFrame,
    datetime_cols: List[str],
    numeric_cols: List[str],
    focus_column: str,
    aggregation: str,
) -> Optional[VisualizationSpec]:
    if not datetime_cols or not numeric_cols:
        return None

    date_column = datetime_cols[0]
    value_column = focus_column if focus_column in numeric_cols else numeric_cols[0]
    metric = "mean" if aggregation == "mean" else "sum"

    working = df[[date_column, value_column]].dropna()
    grouped = (
        working.groupby(date_column, as_index=False)[value_column].mean()
        if metric == "mean"
        else working.groupby(date_column, as_index=False)[value_column].sum()
    )
    grouped = grouped.sort_values(date_column).tail(60).copy()
    grouped[date_column] = grouped[date_column].astype(str)

    labels = grouped[date_column].tolist()
    values = [float(value) for value in grouped[value_column].tolist()]
    insights = generate_query_insights(df, "trend", labels, values)

    return _spec(
        chart_type="line",
        x_axis=date_column,
        y_axis=value_column,
        aggregation=metric,
        title=f"{value_column} over {date_column}",
        reasoning=f"Detected a time-based relationship between '{date_column}' and '{value_column}', so a line chart best shows the trend.",
        data_preview=grouped.to_dict(orient="records"),
        insights=insights,
    )


def _build_comparison(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    focus_column: str,
    group_column: str,
    aggregation: str,
) -> Optional[VisualizationSpec]:
    if not categorical_cols and not numeric_cols:
        return None

    category_column = group_column if group_column in categorical_cols else (categorical_cols[0] if categorical_cols else "")
    value_column = focus_column if focus_column in numeric_cols else (numeric_cols[0] if numeric_cols else "")

    if category_column and value_column:
        working = df[[category_column, value_column]].dropna()
        metric = "mean" if aggregation == "mean" else "sum"
        grouped = (
            working.groupby(category_column, as_index=False)[value_column].mean()
            if metric == "mean"
            else working.groupby(category_column, as_index=False)[value_column].sum()
        )
        grouped = grouped.sort_values(value_column, ascending=False).head(MAX_CATEGORIES).copy()
        grouped[category_column] = grouped[category_column].astype(str)
        labels = grouped[category_column].tolist()
        values = [float(value) for value in grouped[value_column].tolist()]
        insights = generate_query_insights(df, "comparison", labels, values)

        return _spec(
            chart_type="bar",
            x_axis=category_column,
            y_axis=value_column,
            aggregation=metric,
            title=f"{value_column} by {category_column}",
            reasoning=f"Detected categorical-to-numeric comparison, so a bar chart is the clearest way to compare '{value_column}' across '{category_column}'.",
            data_preview=grouped.to_dict(orient="records"),
            insights=insights,
        )

    if category_column:
        counts = df[category_column].dropna().astype(str).value_counts().head(MAX_CATEGORIES)
        labels = counts.index.tolist()
        values = [float(value) for value in counts.values]
        insights = generate_query_insights(df, "comparison", labels, values)

        return _spec(
            chart_type="bar",
            x_axis=category_column,
            y_axis="count",
            aggregation="count",
            title=f"Count by {category_column}",
            reasoning=f"Only categorical structure was available, so the assistant counted records in '{category_column}'.",
            data_preview=[{category_column: label, "count": value} for label, value in zip(labels, values)],
            insights=insights,
        )

    return None


def _build_distribution(
    df: pd.DataFrame,
    numeric_cols: List[str],
    categorical_cols: List[str],
    focus_column: str,
) -> Optional[VisualizationSpec]:
    if focus_column in numeric_cols or (not focus_column and numeric_cols):
        value_column = focus_column if focus_column in numeric_cols else numeric_cols[0]
        series = pd.to_numeric(df[value_column], errors="coerce").dropna()
        if series.empty:
            return None
        bin_count = min(12, max(5, len(series) // 15))
        bins = pd.cut(series, bins=bin_count)
        counts = bins.value_counts().sort_index()
        labels = [str(label) for label in counts.index]
        values = [float(value) for value in counts.values]
        insights = generate_query_insights(df, "distribution", labels, values)

        return _spec(
            chart_type="histogram",
            x_axis="label",
            y_axis="value",
            aggregation="count",
            title=f"Distribution of {value_column}",
            reasoning=f"Detected a single numeric focus column, so a histogram-style distribution best shows how '{value_column}' is spread.",
            data_preview=[{"label": label, "value": value} for label, value in zip(labels, values)],
            insights=insights,
        )

    if focus_column in categorical_cols or (not focus_column and categorical_cols):
        category_column = focus_column if focus_column in categorical_cols else categorical_cols[0]
        counts = df[category_column].dropna().astype(str).value_counts().head(MAX_CATEGORIES)
        labels = counts.index.tolist()
        values = [float(value) for value in counts.values]
        insights = generate_query_insights(df, "distribution", labels, values)

        return _spec(
            chart_type="pie",
            x_axis=category_column,
            y_axis="count",
            aggregation="count",
            title=f"Distribution of {category_column}",
            reasoning=f"Detected a categorical distribution request, so a pie chart shows the share of each '{category_column}' category.",
            data_preview=[{"label": label, "value": value} for label, value in zip(labels, values)],
            insights=insights,
        )

    return None


def _build_scatter(
    df: pd.DataFrame,
    numeric_cols: List[str],
    focus_column: str,
    group_column: str,
) -> Optional[VisualizationSpec]:
    if len(numeric_cols) < 2:
        return None

    x_axis = group_column if group_column in numeric_cols else numeric_cols[0]
    y_axis = focus_column if focus_column in numeric_cols and focus_column != x_axis else ""
    if not y_axis:
        y_axis = next((column for column in numeric_cols if column != x_axis), numeric_cols[0])

    preview = df[[x_axis, y_axis]].dropna().head(120)
    if preview.empty:
        return None

    return _spec(
        chart_type="scatter",
        x_axis=x_axis,
        y_axis=y_axis,
        aggregation="none",
        title=f"{y_axis} vs {x_axis}",
        reasoning=f"Detected two numeric dimensions, so a scatter plot is the best fit for relationship analysis.",
        data_preview=preview.to_dict(orient="records"),
        insights=[
            f"Exploring the relationship between '{x_axis}' and '{y_axis}' can reveal clustering, linear movement, or outliers."
        ],
    )


def _build_pass_fail(
    df: pd.DataFrame,
    categorical_cols: List[str],
    numeric_cols: List[str],
    focus_column: str,
) -> Optional[VisualizationSpec]:
    from .dataset_intelligence import match_column
    result_col = match_column("result status outcome pass fail", df.columns.tolist(), categorical_cols)
    if not result_col:
        # Derive from a marks/score column
        marks_col = match_column("total marks score percentage obtained", df.columns.tolist(),
                                 [c for c in numeric_cols])
        if marks_col and pd.api.types.is_numeric_dtype(df[marks_col]):
            s = pd.to_numeric(df[marks_col], errors="coerce").dropna()
            threshold = float(s.max() * 0.4) if not s.empty else 40.0
            df = df.copy()
            df["Result"] = df[marks_col].apply(
                lambda v: "Pass" if pd.notna(v) and float(v) >= threshold else "Fail"
            )
            result_col = "Result"

    if not result_col:
        return None

    counts = df[result_col].dropna().astype(str).value_counts()
    labels = [str(l) for l in counts.index]
    values = [float(v) for v in counts.values]
    insights = generate_query_insights(df, "pass_fail", labels, values)

    # Enrich with pass/fail specific insight
    total = sum(values)
    pass_i = next((i for i, l in enumerate(labels) if "pass" in l.lower()), None)
    fail_i = next((i for i, l in enumerate(labels) if "fail" in l.lower()), None)
    if pass_i is not None and fail_i is not None and total:
        pass_pct = round(values[pass_i] / total * 100, 1)
        fail_pct = round(values[fail_i] / total * 100, 1)
        verdict = "majority passed" if pass_pct > 50 else "majority failed — intervention needed"
        insights.insert(0,
            f"{pass_pct}% passed ({int(values[pass_i])} records) and "
            f"{fail_pct}% failed ({int(values[fail_i])} records) — {verdict}."
        )

    return _spec(
        chart_type="bar",
        x_axis=result_col,
        y_axis="count",
        aggregation="count",
        title=f"Pass vs Fail — {result_col}",
        reasoning=f"Counted each category in '{result_col}' to show pass/fail breakdown.",
        data_preview=[{"label": l, "value": v} for l, v in zip(labels, values)],
        insights=insights[:5],
    )


def _build_grade_dist(
    df: pd.DataFrame,
    categorical_cols: List[str],
    focus_column: str,
) -> Optional[VisualizationSpec]:
    from .dataset_intelligence import match_column
    grade_col = (
        focus_column if focus_column in categorical_cols
        else match_column("grade gr letter cgpa gpa", df.columns.tolist(), categorical_cols)
    )
    if not grade_col:
        return None

    counts = df[grade_col].dropna().astype(str).value_counts()
    # Sort by standard academic grade order where possible
    grade_order = ["O", "A+", "A", "B+", "B", "C", "D", "P", "PP", "F", "DX", "AB", "W"]
    present = [g for g in grade_order if g in counts.index]
    rest = [g for g in counts.index if g not in grade_order]
    ordered_index = [g for g in (present + rest) if g in counts.index]
    counts = counts.reindex(ordered_index)

    labels = [str(l) for l in counts.index]
    values = [float(v) for v in counts.values]
    insights = generate_query_insights(df, "comparison", labels, values)

    return _spec(
        chart_type="bar",
        x_axis=grade_col,
        y_axis="count",
        aggregation="count",
        title=f"Grade Distribution — {grade_col}",
        reasoning=f"Counted each grade in '{grade_col}' and sorted by academic order.",
        data_preview=[{"label": l, "value": v} for l, v in zip(labels, values)],
        insights=insights,
    )


def _build_boxplot(
    df: pd.DataFrame,
    numeric_cols: List[str],
    focus_column: str,
) -> Optional[VisualizationSpec]:
    col = focus_column if focus_column in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    if not col:
        return None

    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if len(s) < 5:
        return None

    q1 = float(s.quantile(0.25))
    q2 = float(s.quantile(0.50))
    q3 = float(s.quantile(0.75))
    iqr = q3 - q1
    lower_fence = float(s[s >= q1 - 1.5 * iqr].min())
    upper_fence = float(s[s <= q3 + 1.5 * iqr].max())
    outliers = s[(s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)]

    insights = [
        f"'{col}' median is {q2:,.2f} (Q1: {q1:,.2f}, Q3: {q3:,.2f}, IQR: {iqr:,.2f}).",
        f"Normal range: {lower_fence:,.2f} – {upper_fence:,.2f}.",
    ]
    if not outliers.empty:
        insights.append(
            f"{len(outliers)} outlier(s) detected outside the IQR fences "
            f"(min: {outliers.min():,.2f}, max: {outliers.max():,.2f})."
        )
    else:
        insights.append(f"No outliers detected in '{col}' using the IQR method.")

    return _spec(
        chart_type="box",
        x_axis=col,
        y_axis="value",
        aggregation="none",
        title=f"Box Plot — {col}",
        reasoning=f"Box plot shows the spread and outliers of '{col}' using quartiles.",
        data_preview=[
            {"label": "Min", "value": float(s.min())},
            {"label": "Q1", "value": q1},
            {"label": "Median", "value": q2},
            {"label": "Q3", "value": q3},
            {"label": "Max", "value": float(s.max())},
            {"label": "Outliers", "value": float(len(outliers))},
        ],
        insights=insights,
    )


def _spec(
    chart_type: str,
    x_axis: Optional[str],
    y_axis: Optional[str],
    aggregation: str,
    title: str,
    reasoning: str,
    data_preview: List[dict],
    insights: List[str],
) -> VisualizationSpec:
    top_percentage = 0.0
    labeled_values = [row.get("value") for row in data_preview if isinstance(row, dict) and isinstance(row.get("value"), (int, float))]
    if labeled_values:
        total = sum(labeled_values)
        if total:
            top_percentage = round(max(labeled_values) / total * 100, 1)

    return VisualizationSpec(
        chart_type=chart_type,
        x_axis=x_axis,
        y_axis=y_axis,
        aggregation=aggregation,
        title=title,
        reasoning=reasoning,
        data_preview=data_preview,
        insight=insights[0] if insights else "",
        insights=insights,
        top_percentage=top_percentage,
    )
