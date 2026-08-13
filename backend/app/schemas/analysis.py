"""Pydantic schemas for AI analysis results."""

from pydantic import BaseModel, Field
from typing import Optional, Dict
from datetime import datetime


class AnalysisResponse(BaseModel):
    id: int
    study_id: int
    model_name: str
    model_version: str
    predicted_class: str
    confidence_score: float
    confidence_tier: str           # high | medium | low | inconclusive
    raw_probabilities: Dict[str, float]
    gradcam_path: Optional[str] = None
    inference_time_ms: Optional[float] = None
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class AnalysisTriggerRequest(BaseModel):
    model_name: Optional[str] = Field(
        default=None,
        description="Override the default model. If None, uses config ACTIVE_CLASSIFIER."
    )
