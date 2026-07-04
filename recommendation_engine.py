from typing import List

import pandas as pd


def build_recommendations(df: pd.DataFrame) -> List[str]:
    recommendations: List[str] = [
        "Use the dashboard filters to compare segments before drawing conclusions.",
        "Run anomaly detection after cleaning to highlight unusual records early.",
    ]

    if len(df.select_dtypes(include=["number"]).columns) >= 2:
        recommendations.append(
            "Train a predictive model on the strongest numeric drivers to forecast future trends."
        )

    if len(df.columns) >= 3:
        recommendations.append(
            "Create a personalized dashboard with one KPI tile, one trend chart, and one category comparison chart."
        )

    return recommendations[:4]
