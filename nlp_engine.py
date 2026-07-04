from typing import Dict, List, Tuple

from .dataset_intelligence import is_identifier, match_column


INTENT_RULES: List[Tuple[List[str], str, str, str]] = [
    (["predict", "forecast", "future", "next", "projection", "extrapolate"], "prediction", "line", "sum"),
    (["pass", "fail", "result", "outcome", "cleared", "detained", "passed", "failed"], "pass_fail", "bar", "count"),
    (["grade", "grades", "gpa", "grade point", "letter grade", "cgpa"], "grade_dist", "bar", "count"),
    (["trend", "over time", "monthly", "weekly", "daily", "yearly", "time series", "growth"], "trend", "line", "sum"),
    (["outlier", "box plot", "boxplot", "quartile", "iqr", "whisker"], "boxplot", "box", "none"),
    (["histogram", "frequency", "bin", "bins", "range of"], "histogram", "histogram", "count"),
    (["distribution", "spread", "breakdown", "share", "proportion", "pie", "composition"], "distribution", "pie", "count"),
    (["relationship", "correlation", "scatter", "versus", "against", "impact of", "effect of"], "relationship", "scatter", "none"),
    (["compare", "comparison", "highest", "lowest", "top", "by ", "across", "wise", "per ", "rank", "best", "worst"], "comparison", "bar", "sum"),
    (["count", "how many", "number of", "frequency of"], "comparison", "bar", "count"),
    (["summary", "overview", "describe", "statistics", "stats", "profile", "analyze", "analyse", "show me", "tell me about"], "summary", "bar", "count"),
]

SUM_KEYWORDS = {"sales", "revenue", "amount", "profit", "cost", "value", "score", "marks", "total", "sum", "gp", "cie", "see", "salary", "income", "expense", "budget"}
MEAN_KEYWORDS = {"average", "avg", "mean", "per capita"}


def interpret_query(query: str, columns: List[str]) -> Dict[str, str]:
    normalized = query.lower().strip()
    intent, chart_type, aggregation = "summary", "bar", "count"

    for keywords, candidate_intent, candidate_chart, candidate_aggregation in INTENT_RULES:
        if any(keyword in normalized for keyword in keywords):
            intent = candidate_intent
            chart_type = candidate_chart
            aggregation = candidate_aggregation
            break

    if any(keyword in normalized for keyword in MEAN_KEYWORDS):
        aggregation = "mean"
    elif any(keyword in normalized for keyword in SUM_KEYWORDS):
        aggregation = "sum"

    safe_columns = [column for column in columns if not is_identifier(column)]
    focus_column = match_column(normalized, columns, safe_columns)

    group_column = ""
    if " by " in normalized:
        group_column = match_column(normalized.split(" by ", 1)[1], columns, safe_columns)

    return {
        "intent": intent,
        "chart_type": chart_type,
        "focus_column": focus_column,
        "group_column": group_column,
        "aggregation": aggregation,
    }


def auto_intent_from_structure(
    numeric_cols: List[str],
    categorical_cols: List[str],
    datetime_cols: List[str],
) -> Dict[str, str]:
    safe_categories = [column for column in categorical_cols if not is_identifier(column)]

    if datetime_cols and numeric_cols:
        return {
            "intent": "trend",
            "chart_type": "line",
            "focus_column": numeric_cols[0],
            "group_column": datetime_cols[0],
            "aggregation": "sum",
        }
    if safe_categories and numeric_cols:
        return {
            "intent": "comparison",
            "chart_type": "bar",
            "focus_column": numeric_cols[0],
            "group_column": safe_categories[0],
            "aggregation": "sum",
        }
    if len(numeric_cols) >= 2:
        return {
            "intent": "relationship",
            "chart_type": "scatter",
            "focus_column": numeric_cols[1],
            "group_column": numeric_cols[0],
            "aggregation": "none",
        }
    if numeric_cols:
        return {
            "intent": "distribution",
            "chart_type": "histogram",
            "focus_column": numeric_cols[0],
            "group_column": "",
            "aggregation": "count",
        }
    if safe_categories:
        return {
            "intent": "comparison",
            "chart_type": "bar",
            "focus_column": safe_categories[0],
            "group_column": "",
            "aggregation": "count",
        }
    return {
        "intent": "summary",
        "chart_type": "bar",
        "focus_column": "",
        "group_column": "",
        "aggregation": "count",
    }
