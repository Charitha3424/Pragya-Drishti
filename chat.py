"""
Conversational chat endpoint for PragyaDrishti.
Accepts a natural language message and dataset context,
returns a plain-language reply with data-driven insights.
"""
from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..services.dataset_intelligence import infer_structure, normalize_dataset
from ..services.insight_generator import generate_dataset_insights
from ..services.nlp_engine import interpret_query
from ..services.visualization_engine import build_visualization
from pydantic import BaseModel
from typing import Optional


router = APIRouter(prefix="/chat", tags=["chat"])
DATA_DIR = settings.cleaned_dir


class ChatRequest(BaseModel):
    dataset_id: str
    message: str
    context: Optional[str] = None


class ChatResponse(BaseModel):
    reply: str
    intent: str
    chart_type: Optional[str] = None
    dataset_id: str


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    dataset_path = DATA_DIR / f"{payload.dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found. Upload a file first.")

    df = normalize_dataset(pd.read_csv(dataset_path))
    structure = infer_structure(df)
    parsed = interpret_query(payload.message, df.columns.tolist())
    intent = parsed["intent"]

    # Build visualization to get chart-specific insights
    viz = build_visualization(
        df=df,
        intent=intent,
        chart_type=parsed["chart_type"],
        focus_column=parsed["focus_column"],
        aggregation=parsed.get("aggregation", "count"),
        group_column=parsed.get("group_column", ""),
    )

    # Compose a conversational reply
    insights = viz.insights or generate_dataset_insights(df)
    insight_text = " ".join(insights[:3])

    reply_parts = [
        f"Here's what I found for your query: \"{payload.message}\".",
        f"I generated a **{viz.chart_type} chart** titled \"{viz.title}\".",
        viz.reasoning,
    ]
    if insight_text:
        reply_parts.append(f"Key insight: {insight_text}")

    reply_parts.append(
        f"The dataset has {structure.numeric_columns.__len__()} numeric and "
        f"{structure.categorical_columns.__len__()} categorical columns."
    )

    return ChatResponse(
        reply=" ".join(reply_parts),
        intent=intent,
        chart_type=viz.chart_type,
        dataset_id=payload.dataset_id,
    )
