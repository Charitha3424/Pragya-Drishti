from fastapi import APIRouter, HTTPException
import pandas as pd

from ..core.settings import settings
from ..services.data_cleaning import clean_dataframe

router = APIRouter(prefix="/clean", tags=["clean"])
DATA_DIR = settings.cleaned_dir


@router.post("/{dataset_id}")
async def clean_dataset(dataset_id: str):
    path = DATA_DIR / f"{dataset_id}.csv"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset not found.")

    df = pd.read_csv(path)
    cleaned, summary = clean_dataframe(df)

    # Overwrite cleaned file
    cleaned.to_csv(path, index=False)

    # Safe sample rows
    sample = cleaned.head(10).copy()
    for c in sample.columns:
        if pd.api.types.is_datetime64_any_dtype(sample[c]):
            sample[c] = sample[c].astype(str)

    return {
        "dataset_id": dataset_id,
        "rows_after": int(cleaned.shape[0]),
        "columns": cleaned.columns.tolist(),
        "cleaning_summary": summary,
        "preview": sample.to_dict(orient="records"),
    }
