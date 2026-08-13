"""Analyses API router."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.schemas.analysis import AnalysisResponse, AnalysisTriggerRequest
from backend.app.services.analysis_service import AnalysisService
from backend.app.db.session import get_db
from backend.app.core.security import get_current_doctor
from backend.app.models.doctor import Doctor

router = APIRouter(prefix="/studies", tags=["analyses"])


@router.post("/{study_id}/analyze", response_model=AnalysisResponse)
def run_analysis(
    study_id: int,
    request: AnalysisTriggerRequest,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Trigger the AI inference pipeline for a specific study."""
    service = AnalysisService(db)
    return service.run_analysis(current_doctor, study_id, request)


@router.get("/{study_id}/analysis", response_model=AnalysisResponse)
def get_analysis(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Get the AI analysis results for a specific study."""
    service = AnalysisService(db)
    return service.get_analysis(study_id)


@router.get("/{study_id}/gradcam")
def get_gradcam(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Download the Grad-CAM heatmap overlay image."""
    service = AnalysisService(db)
    analysis = service.get_analysis(study_id)
    if not analysis.gradcam_path:
        return {"message": "Grad-CAM not available for this analysis"}
    return FileResponse(analysis.gradcam_path)
