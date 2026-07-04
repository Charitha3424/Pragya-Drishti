from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..models.schemas import AutoMLRequest, AutoMLResponse
from ..services.automl_engine import run_automl


router = APIRouter(prefix="/automl", tags=["automl"])
DATA_DIR = settings.cleaned_dir


@router.post("", response_model=AutoMLResponse)
async def automl(payload: AutoMLRequest) -> AutoMLResponse:
    dataset_path = DATA_DIR / f"{payload.dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = pd.read_csv(dataset_path)
    if payload.target_column not in df.columns:
        raise HTTPException(status_code=400, detail="Target column does not exist in the dataset.")

    return run_automl(df, payload.dataset_id, payload.target_column, payload.problem_type)
