"""Pydantic schemas for study operations."""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class StudyCreate(BaseModel):
    patient_code: str = Field(..., description="Pseudonymous patient identifier")
    modality: str = Field(default="MRI", description="Imaging modality: MRI, CT, XR")


class StudyResponse(BaseModel):
    id: int
    patient_id: int
    doctor_id: int
    image_path: str
    modality: str
    status: str
    upload_date: Optional[datetime] = None

    class Config:
        from_attributes = True


class StudyListResponse(BaseModel):
    data: list[StudyResponse]
    total: int
    page: int
    page_size: int
