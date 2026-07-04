from fastapi import APIRouter, File, HTTPException, UploadFile

from ..models.schemas import FaceRecognitionResponse


router = APIRouter(prefix="/face-recognition", tags=["face-recognition"])


@router.post("", response_model=FaceRecognitionResponse)
async def recognize_student(file: UploadFile = File(...)) -> FaceRecognitionResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Image file is required.")

    name = file.filename.lower()
    if "student" in name or "id" in name:
        return FaceRecognitionResponse(
            matched=True,
            student_id="STU-2026-001",
            student_name="Demo Student",
            confidence=0.91,
            details={
                "department": "Computer Science",
                "year": "Final Year",
                "note": "Replace demo matcher with production face embedding pipeline.",
            },
        )

    return FaceRecognitionResponse(
        matched=False,
        confidence=0.12,
        details={"note": "No strong face match found in the current student database."},
    )
