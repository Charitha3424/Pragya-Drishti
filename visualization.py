from fastapi import APIRouter, HTTPException, Query
import pandas as pd

from ..core.settings import settings
from ..services.dataset_intelligence import normalize_dataset
from ..services.visualization_engine import build_visualization


router = APIRouter(prefix="/visualization", tags=["visualization"])
DATA_DIR = settings.cleaned_dir


@router.get("/{dataset_id}")
async def get_visualization(dataset_id: str, intent: str = Query(default="summary")):
    dataset_path = DATA_DIR / f"{dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = normalize_dataset(pd.read_csv(dataset_path))
    return build_visualization(df=df, intent=intent, chart_type="bar")
