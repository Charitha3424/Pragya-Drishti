from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class DatasetProfile(BaseModel):
    file_name: str
    rows: int
    columns: int
    numeric_columns: List[str]
    categorical_columns: List[str]
    datetime_columns: List[str]
    missing_values: Dict[str, int]
    duplicate_rows: int
    sample_rows: List[Dict[str, Any]]


class UploadResponse(BaseModel):
    dataset_id: str
    profile: DatasetProfile
    cleaning_summary: Dict[str, Any]
    insights: List[str]


class AnalystReport(BaseModel):
    summary: Dict[str, Any]
    key_findings: List[str]
    trends: List[str]
    anomalies: List[Dict[str, Any]]
    correlations: List[str]
    viz_suggestions: List[Dict[str, str]]


class DatasetSummary(BaseModel):
    dataset_id: str
    columns: List[str]
    numeric_columns: List[str]
    categorical_columns: List[str]
    datetime_columns: List[str]
    rows: int
    sample_rows: List[Dict[str, Any]]
    insights: List[str]
    report: Optional[AnalystReport] = None


class QueryRequest(BaseModel):
    dataset_id: str
    query: str = Field(..., min_length=3)


class VisualizationSpec(BaseModel):
    chart_type: str
    x_axis: Optional[str] = None
    y_axis: Optional[str] = None
    aggregation: Optional[str] = None
    title: str
    reasoning: str
    data_preview: List[Dict[str, Any]]
    insight: str = ""
    insights: List[str] = []
    top_percentage: float = 0.0


class QueryResponse(BaseModel):
    dataset_id: str
    query: str
    intent: str
    visualization: VisualizationSpec
    insights: List[str]
    recommendations: List[str]
    report: Optional[AnalystReport] = None


class PredictRequest(BaseModel):
    dataset_id: str
    target_column: str
    steps: int = Field(default=5, ge=1, le=30)


class PredictResponse(BaseModel):
    dataset_id: str
    target_column: str
    model: str
    predictions: List[Dict[str, Any]]
    explanation: str
    metrics: Dict[str, float]


class AutoMLRequest(BaseModel):
    dataset_id: str
    target_column: str
    problem_type: Optional[str] = None


class AutoMLResponse(BaseModel):
    dataset_id: str
    target_column: str
    problem_type: str
    selected_model: str
    metrics: Dict[str, float]
    feature_columns: List[str]
    recommendations: List[str]


class AlertItem(BaseModel):
    column: str
    alert_type: str
    severity: str
    message: str


class AlertsResponse(BaseModel):
    dataset_id: str
    alerts: List[AlertItem]


class FaceRecognitionResponse(BaseModel):
    matched: bool
    student_id: Optional[str] = None
    student_name: Optional[str] = None
    confidence: float = 0.0
    details: Dict[str, Any] = Field(default_factory=dict)
