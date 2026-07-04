from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..core.settings import settings
from ..database.crud import create_dataset_record
from ..database.models import DatasetRecord
from ..models.schemas import UploadResponse
from ..services.data_cleaning import clean_dataframe
from ..services.data_processing import build_profile
from ..services.insight_generator import generate_dataset_insights
from ..utils.file_handler import load_dataframe, save_upload


router = APIRouter(prefix="/upload", tags=["upload"])


@router.post("/", response_model=UploadResponse)
async def upload_dataset(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A dataset file is required.")

    try:
        dataset_id, saved_path = await save_upload(file)
        df = load_dataframe(saved_path)
        cleaned_df, cleaning_summary = clean_dataframe(df)
        cleaned_path = Path(settings.cleaned_dir / f"{dataset_id}.csv")
        cleaned_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(cleaned_path, index=False)
        create_dataset_record(
            DatasetRecord(
                dataset_id=dataset_id,
                file_name=file.filename,
                source_path=str(saved_path),
                cleaned_path=str(cleaned_path),
                columns=cleaned_df.columns.tolist(),
                row_count=int(cleaned_df.shape[0]),
                notes={"cleaning_summary": cleaning_summary},
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to upload dataset: {exc}") from exc

    return UploadResponse(
        dataset_id=dataset_id,
        profile=build_profile(cleaned_df, file.filename),
        cleaning_summary=cleaning_summary,
        insights=generate_dataset_insights(cleaned_df),
    )
