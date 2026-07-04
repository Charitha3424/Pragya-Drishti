from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..models.schemas import AlertsResponse
from ..services.anomaly_detection import detect_alerts


router = APIRouter(prefix="/alerts", tags=["alerts"])
DATA_DIR = settings.cleaned_dir


@router.get("/{dataset_id}", response_model=AlertsResponse)
async def get_alerts(dataset_id: str) -> AlertsResponse:
    dataset_path = DATA_DIR / f"{dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = pd.read_csv(dataset_path)
    return AlertsResponse(dataset_id=dataset_id, alerts=detect_alerts(df))
