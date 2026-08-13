"""Study service."""

import os
import uuid
from typing import List, Tuple, Optional
from sqlalchemy.orm import Session
from fastapi import UploadFile, HTTPException, status
from pathlib import Path

from backend.app.schemas.study import StudyCreate
from backend.app.repositories.study_repo import StudyRepository
from backend.app.repositories.patient_repo import PatientRepository
from backend.app.repositories.audit_repo import AuditRepository
from backend.app.models.study import Study
from backend.app.core.config import settings
from backend.app.models.doctor import Doctor


class StudyService:
    def __init__(self, db: Session):
        self.db = db
        self.study_repo = StudyRepository(db)
        self.patient_repo = PatientRepository(db)
        self.audit_repo = AuditRepository(db)

    async def create_study(self, doctor: Doctor, data: StudyCreate, file: UploadFile) -> Study:
        # Validate file
        allowed_types = ["image/jpeg", "image/png", "image/dicom", "application/dicom"]
        if file.content_type not in allowed_types and not file.filename.endswith(('.dcm', '.jpg', '.png')):
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported file type")

        # Create patient if not exists
        patient = self.patient_repo.get_or_create(data.patient_code)

        # Save file
        ext = os.path.splitext(file.filename)[1] if file.filename else ".jpg"
        unique_filename = f"{uuid.uuid4()}{ext}"
        file_path = settings.upload_path / unique_filename
        
        content = await file.read()
        if len(content) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File too large")
            
        with open(file_path, "wb") as f:
            f.write(content)

        # Create study
        study = Study(
            patient_id=patient.id,
            doctor_id=doctor.id,
            image_path=str(file_path),
            modality=data.modality,
            status="uploaded"
        )
        study = self.study_repo.create(study)
        
        # Audit log
        self.audit_repo.log_action(doctor.id, "study.upload", "study", study.id, {"filename": file.filename})
        
        return study

    def get_study(self, study_id: int) -> Study:
        study = self.study_repo.get_by_id(study_id)
        if not study:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")
        return study

    def list_studies(self, skip: int = 0, limit: int = 100, status_filter: Optional[str] = None) -> Tuple[List[Study], int]:
        return self.study_repo.list_studies(skip, limit, status_filter)
