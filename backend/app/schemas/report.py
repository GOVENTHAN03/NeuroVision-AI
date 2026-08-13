"""Pydantic schemas for clinical reports."""

from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class ReportResponse(BaseModel):
    id: int
    study_id: int
    pdf_path: Optional[str] = None
    is_final: bool
    generated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class ReportContent(BaseModel):
    """Schema representing the structured JSON data inside a report."""
    patient_id: str
    study_date: str
    model_used: str
    possible_finding: str
    confidence: float
    confidence_tier: str
    ai_recommendation: str
    doctor_notes: Optional[str]
    final_diagnosis: Optional[str]
    disclaimer: str
