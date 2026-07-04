from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..models.schemas import PredictRequest, PredictResponse
from ..services.dataset_intelligence import normalize_dataset
from ..services.prediction_engine import run_prediction


router = APIRouter(prefix="/predict", tags=["predict"])
DATA_DIR = settings.cleaned_dir


@router.post("", response_model=PredictResponse)
async def predict(payload: PredictRequest) -> PredictResponse:
    dataset_path = DATA_DIR / f"{payload.dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = normalize_dataset(pd.read_csv(dataset_path))
    try:
        return run_prediction(df, payload.dataset_id, payload.target_column, payload.steps)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
