from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

from ..models.schemas import PredictResponse
from .dataset_intelligence import infer_structure, normalize_dataset


def run_prediction(
    df: pd.DataFrame,
    dataset_id: str,
    target_column: str,
    steps: int,
) -> PredictResponse:
    prepared = normalize_dataset(df)
    if target_column not in prepared.columns:
        raise ValueError(f"Target column '{target_column}' does not exist in the dataset.")

    structure = infer_structure(prepared)
    if target_column not in structure.numeric_columns:
        raise ValueError("Prediction currently requires a numeric target column.")

    if structure.datetime_columns:
        return _run_time_series_prediction(prepared, dataset_id, target_column, structure.datetime_columns[0], steps)
    return _run_sequence_prediction(prepared, dataset_id, target_column, steps)


def _run_time_series_prediction(
    df: pd.DataFrame,
    dataset_id: str,
    target_column: str,
    datetime_column: str,
    steps: int,
) -> PredictResponse:
    working = df[[datetime_column, target_column]].dropna().sort_values(datetime_column).copy()
    if len(working) < 6:
        raise ValueError("Need at least 6 valid time-series rows to generate a forecast.")

    aggregated = (
        working.groupby(datetime_column, as_index=False)[target_column]
        .mean()
        .sort_values(datetime_column)
        .reset_index(drop=True)
    )

    x = np.arange(len(aggregated)).reshape(-1, 1)
    y = aggregated[target_column].astype(float).to_numpy()

    model = LinearRegression()
    model.fit(x, y)
    fitted = model.predict(x)

    future_x = np.arange(len(aggregated), len(aggregated) + steps).reshape(-1, 1)
    future_y = model.predict(future_x)

    frequency = pd.infer_freq(aggregated[datetime_column]) or "D"
    last_timestamp = aggregated[datetime_column].iloc[-1]
    future_dates = pd.date_range(start=last_timestamp, periods=steps + 1, freq=frequency)[1:]

    predictions = [
        {
            "step": index + 1,
            "timestamp": future_dates[index].strftime("%Y-%m-%d"),
            "predicted_value": round(float(value), 4),
        }
        for index, value in enumerate(future_y)
    ]

    return PredictResponse(
        dataset_id=dataset_id,
        target_column=target_column,
        model="LinearRegression",
        predictions=predictions,
        explanation=(
            f"Detected a time series using '{datetime_column}' and forecasted '{target_column}' "
            f"for the next {steps} time step(s)."
        ),
        metrics={
            "r2_score": round(float(r2_score(y, fitted)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, fitted))), 4),
        },
    )


def _run_sequence_prediction(
    df: pd.DataFrame,
    dataset_id: str,
    target_column: str,
    steps: int,
) -> PredictResponse:
    series = pd.to_numeric(df[target_column], errors="coerce").dropna().reset_index(drop=True)
    if len(series) < 6:
        raise ValueError("Need at least 6 valid numeric rows to generate a prediction.")

    x = np.arange(len(series)).reshape(-1, 1)
    y = series.to_numpy()

    model = LinearRegression()
    model.fit(x, y)
    fitted = model.predict(x)
    future_x = np.arange(len(series), len(series) + steps).reshape(-1, 1)
    future_y = model.predict(future_x)

    predictions = [
        {"step": int(step), "predicted_value": round(float(value), 4)}
        for step, value in zip(range(len(series) + 1, len(series) + steps + 1), future_y)
    ]

    return PredictResponse(
        dataset_id=dataset_id,
        target_column=target_column,
        model="LinearRegression",
        predictions=predictions,
        explanation=(
            f"No datetime column was detected, so PragyaDrishti forecasted '{target_column}' "
            f"across the next {steps} sequential step(s)."
        ),
        metrics={
            "r2_score": round(float(r2_score(y, fitted)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(y, fitted))), 4),
        },
    )
