"""Studies API router."""

from fastapi import APIRouter, Depends, UploadFile, File, Form, status, Query
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from typing import Optional

from backend.app.schemas.study import StudyCreate, StudyResponse, StudyListResponse
from backend.app.services.study_service import StudyService
from backend.app.db.session import get_db
from backend.app.core.security import get_current_doctor
from backend.app.models.doctor import Doctor

from medical_ai.preprocessing.patient_validator import validate_patient_identifier

router = APIRouter(prefix="/studies", tags=["studies"])


@router.post("", response_model=StudyResponse, status_code=status.HTTP_201_CREATED)
async def create_study(
    patient_code: str = Form(...),
    modality: str = Form("MRI"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Upload a new medical scan and create a study record."""
    is_valid, clean_id, reason = validate_patient_identifier(patient_code, file.filename)
    if not is_valid:
        from fastapi import HTTPException
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"error": "INVALID_PATIENT_IDENTIFIER", "reason": reason}
        )
    service = StudyService(db)
    data = StudyCreate(patient_code=clean_id, modality=modality)
    return await service.create_study(current_doctor, data, file)



@router.get("", response_model=StudyListResponse)
def list_studies(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=100),
    status_filter: Optional[str] = Query(None, alias="status"),
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """List paginated studies, optionally filtered by status."""
    service = StudyService(db)
    studies, total = service.list_studies(skip, limit, status_filter)
    return StudyListResponse(data=studies, total=total, page=skip//limit + 1, page_size=limit)


@router.get("/{study_id}", response_model=StudyResponse)
def get_study(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Get a specific study by ID."""
    service = StudyService(db)
    return service.get_study(study_id)


@router.get("/{study_id}/image")
def get_study_image(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Download or view the raw study image file."""
    service = StudyService(db)
    study = service.get_study(study_id)
    return FileResponse(study.image_path)
