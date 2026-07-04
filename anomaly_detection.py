from typing import List

import pandas as pd

from ..models.schemas import AlertItem


def detect_alerts(df: pd.DataFrame) -> List[AlertItem]:
    alerts: List[AlertItem] = []
    numeric_df = df.select_dtypes(include=["number"])

    for column in numeric_df.columns:
        series = numeric_df[column].dropna()
        if len(series) < 5:
            continue

        std = series.std()
        if std == 0 or pd.isna(std):
            continue

        z_scores = ((series - series.mean()) / std).abs()
        anomaly_count = int((z_scores > 3).sum())
        if anomaly_count:
            alerts.append(
                AlertItem(
                    column=column,
                    alert_type="anomaly",
                    severity="high" if anomaly_count > 3 else "medium",
                    message=f"Detected {anomaly_count} unusually extreme values in '{column}'.",
                )
            )

    return alerts
