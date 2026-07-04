from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..models.schemas import AnalystReport, QueryRequest, QueryResponse
from ..services.dataset_intelligence import normalize_dataset
from ..services.insight_generator import analyse_dataset, generate_dataset_insights
from ..services.nlp_engine import interpret_query
from ..services.recommendation_engine import build_recommendations
from ..services.visualization_engine import build_visualization


router = APIRouter(prefix="/query", tags=["query"])
DATA_DIR = settings.cleaned_dir


@router.post("", response_model=QueryResponse)
async def query_dataset(payload: QueryRequest) -> QueryResponse:
    dataset_path = DATA_DIR / f"{payload.dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found. Upload data first.")

    df = normalize_dataset(pd.read_csv(dataset_path))
    parsed = interpret_query(payload.query, df.columns.tolist())

    visualization = build_visualization(
        df=df,
        intent=parsed["intent"],
        chart_type=parsed["chart_type"],
        focus_column=parsed["focus_column"],
        aggregation=parsed.get("aggregation", "count"),
        group_column=parsed.get("group_column", ""),
    )

    raw_report = analyse_dataset(df)
    report = AnalystReport(**raw_report)

    return QueryResponse(
        dataset_id=payload.dataset_id,
        query=payload.query,
        intent=parsed["intent"],
        visualization=visualization,
        insights=generate_dataset_insights(df),
        recommendations=build_recommendations(df),
        report=report,
    )
