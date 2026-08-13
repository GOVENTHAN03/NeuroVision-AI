"""Reports API router."""

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from backend.app.schemas.report import ReportResponse, ReportContent
from backend.app.services.report_service import ReportService
from backend.app.db.session import get_db
from backend.app.core.security import get_current_doctor
from backend.app.models.doctor import Doctor

router = APIRouter(prefix="/studies", tags=["reports"])


@router.get("/{study_id}/report", response_model=ReportContent)
def get_report_content(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Get the structured JSON content for the preliminary report."""
    service = ReportService(db)
    return service.generate_report_content(study_id)


@router.get("/{study_id}/report/final", response_model=ReportResponse)
def get_final_report_metadata(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Get metadata for the final approved report."""
    service = ReportService(db)
    return service.get_report(study_id, final_only=True)


@router.get("/{study_id}/report/download")
def download_final_report(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Download the final PDF report."""
    service = ReportService(db)
    report = service.get_report(study_id, final_only=True)
    return FileResponse(report.pdf_path, filename=f"NeuroVision_Report_{study_id}.pdf")
