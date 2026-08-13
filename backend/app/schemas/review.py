"""Pydantic schemas for doctor review and approval workflow."""

from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class ReviewUpdate(BaseModel):
    edited_finding: Optional[str] = Field(None, description="Doctor's corrected finding")
    doctor_notes: Optional[str] = Field(None, description="Clinical notes")


class ApproveRequest(BaseModel):
    final_diagnosis: str = Field(..., description="Doctor's final diagnosis (required to approve)")


class ReviewResponse(BaseModel):
    id: int
    study_id: int
    doctor_id: int
    edited_finding: Optional[str] = None
    doctor_notes: Optional[str] = None
    final_diagnosis: Optional[str] = None
    approved_at: Optional[datetime] = None

    class Config:
        from_attributes = True
