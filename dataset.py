from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..models.schemas import AnalystReport, DatasetSummary
from ..services.dataset_intelligence import infer_structure, normalize_dataset, safe_sample_rows
from ..services.insight_generator import analyse_dataset, generate_dataset_insights


router = APIRouter(prefix="/dataset", tags=["dataset"])
DATA_DIR = settings.cleaned_dir


@router.get("/{dataset_id}", response_model=DatasetSummary)
async def get_dataset_summary(dataset_id: str) -> DatasetSummary:
    dataset_path = DATA_DIR / f"{dataset_id}.csv"
    if not dataset_path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = normalize_dataset(pd.read_csv(dataset_path))
    structure = infer_structure(df)
    raw_report = analyse_dataset(df)

    return DatasetSummary(
        dataset_id=dataset_id,
        columns=df.columns.tolist(),
        numeric_columns=structure.numeric_columns,
        categorical_columns=structure.categorical_columns,
        datetime_columns=structure.datetime_columns,
        rows=int(df.shape[0]),
        sample_rows=safe_sample_rows(df, limit=8),
        insights=generate_dataset_insights(df),
        report=AnalystReport(**raw_report),
    )
