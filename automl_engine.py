from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ..models.schemas import AutoMLResponse


def run_automl(
    df: pd.DataFrame,
    dataset_id: str,
    target_column: str,
    problem_type: Optional[str],
) -> AutoMLResponse:
    inferred = problem_type or _infer_problem_type(df[target_column])
    feature_cols = [c for c in df.columns if c != target_column]

    X, y, used_cols = _prepare_features(df, feature_cols, target_column, inferred)
    if X is None or len(X) < 10:
        return _fallback(dataset_id, target_column, inferred, used_cols)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if inferred == "regression":
        best_name, best_model, metrics = _best_regressor(X_train, X_test, y_train, y_test)
    else:
        best_name, best_model, metrics = _best_classifier(X_train, X_test, y_train, y_test)

    return AutoMLResponse(
        dataset_id=dataset_id,
        target_column=target_column,
        problem_type=inferred,
        selected_model=best_name,
        metrics=metrics,
        feature_columns=used_cols,
        recommendations=_recommendations(inferred, metrics),
    )


# ── Internals ────────────────────────────────────────────────────────────

def _prepare_features(df, feature_cols, target_col, problem_type):
    work = df[feature_cols + [target_col]].dropna()
    if work.empty:
        return None, None, []

    used = []
    X_parts = []
    for col in feature_cols:
        s = work[col]
        if pd.api.types.is_numeric_dtype(s):
            X_parts.append(s.values.reshape(-1, 1))
            used.append(col)
        else:
            try:
                enc = LabelEncoder()
                X_parts.append(enc.fit_transform(s.astype(str)).reshape(-1, 1))
                used.append(col)
            except Exception:
                pass

    if not X_parts:
        return None, None, []

    X = np.hstack(X_parts)
    y_raw = work[target_col]
    if problem_type == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
    else:
        y = pd.to_numeric(y_raw, errors="coerce").fillna(0).values

    return X, y, used


def _best_regressor(X_tr, X_te, y_tr, y_te):
    candidates = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=50, random_state=42),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=50, random_state=42),
    }
    best_name, best_metrics, best_model = None, {"r2_score": -999}, None
    for name, model in candidates.items():
        try:
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            r2 = float(r2_score(y_te, preds))
            rmse = float(np.sqrt(mean_squared_error(y_te, preds)))
            if r2 > best_metrics["r2_score"]:
                best_name = name
                best_metrics = {"r2_score": round(r2, 4), "rmse": round(rmse, 4)}
                best_model = model
        except Exception:
            pass
    return best_name or "LinearRegression", best_model, best_metrics


def _best_classifier(X_tr, X_te, y_tr, y_te):
    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
        "RandomForestClassifier": RandomForestClassifier(n_estimators=50, random_state=42),
        "GradientBoostingClassifier": GradientBoostingClassifier(n_estimators=50, random_state=42),
    }
    best_name, best_metrics, best_model = None, {"accuracy": -1}, None
    for name, model in candidates.items():
        try:
            model.fit(X_tr, y_tr)
            preds = model.predict(X_te)
            acc = float(accuracy_score(y_te, preds))
            f1 = float(f1_score(y_te, preds, average="weighted", zero_division=0))
            if acc > best_metrics["accuracy"]:
                best_name = name
                best_metrics = {"accuracy": round(acc, 4), "f1_score": round(f1, 4)}
                best_model = model
        except Exception:
            pass
    return best_name or "LogisticRegression", best_model, best_metrics


def _infer_problem_type(series: pd.Series) -> str:
    if pd.api.types.is_numeric_dtype(series) and series.nunique() > 20:
        return "regression"
    return "classification"


def _fallback(dataset_id, target_col, problem_type, feature_cols):
    metrics = {"r2_score": 0.0, "rmse": 0.0} if problem_type == "regression" else {"accuracy": 0.0, "f1_score": 0.0}
    return AutoMLResponse(
        dataset_id=dataset_id,
        target_column=target_col,
        problem_type=problem_type,
        selected_model="Insufficient data",
        metrics=metrics,
        feature_columns=feature_cols,
        recommendations=["Upload a larger dataset (at least 10 rows) for AutoML to work."],
    )


def _recommendations(problem_type: str, metrics: Dict) -> List[str]:
    recs = []
    if problem_type == "regression":
        r2 = metrics.get("r2_score", 0)
        if r2 < 0.5:
            recs.append("R² is low — consider adding more relevant features or cleaning outliers.")
        else:
            recs.append(f"Model explains {round(r2*100, 1)}% of variance. Good fit for predictions.")
    else:
        acc = metrics.get("accuracy", 0)
        if acc < 0.7:
            recs.append("Accuracy is below 70% — try balancing classes or adding more training data.")
        else:
            recs.append(f"Model accuracy is {round(acc*100, 1)}%. Ready for deployment with validation.")
    recs.append("Always validate on fresh data before using predictions in production.")
    return recs
