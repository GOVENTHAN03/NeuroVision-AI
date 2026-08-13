"""Report service."""

from sqlalchemy.orm import Session
from fastapi import HTTPException, status
import json
import os
import uuid
from pathlib import Path
from datetime import datetime, timezone

from backend.app.schemas.report import ReportContent
from backend.app.repositories.report_repo import ReportRepository
from backend.app.repositories.study_repo import StudyRepository
from backend.app.repositories.analysis_repo import AnalysisRepository
from backend.app.repositories.review_repo import ReviewRepository
from backend.app.repositories.patient_repo import PatientRepository
from backend.app.models.report import Report
from backend.app.core.config import settings


class ReportService:
    def __init__(self, db: Session):
        self.db = db
        self.report_repo = ReportRepository(db)
        self.study_repo = StudyRepository(db)
        self.analysis_repo = AnalysisRepository(db)
        self.review_repo = ReviewRepository(db)
        self.patient_repo = PatientRepository(db)

    def generate_report_content(self, study_id: int) -> ReportContent:
        study = self.study_repo.get_by_id(study_id)
        if not study:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")

        analysis = self.analysis_repo.get_by_study_id(study_id)
        review = self.review_repo.get_by_study_id(study_id)
        patient = self.patient_repo.get_by_id(study.patient_id)

        if not analysis:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Study has not been analyzed yet")

        # Mandatory disclaimer per requirements
        disclaimer = "This AI output is intended only as a clinical decision support recommendation and must not be considered a confirmed medical diagnosis."

        content = ReportContent(
            patient_id=patient.patient_code if patient else "UNKNOWN",
            study_date=study.upload_date.strftime("%Y-%m-%d"),
            model_used=f"{analysis.model_name} ({analysis.model_version})",
            possible_finding=analysis.predicted_class,
            confidence=analysis.confidence_score,
            confidence_tier=analysis.confidence_tier,
            ai_recommendation="Radiologist review required." if analysis.confidence_tier in ["low", "inconclusive"] else "High confidence finding, review recommended.",
            doctor_notes=review.doctor_notes if review else None,
            final_diagnosis=review.final_diagnosis if review else None,
            disclaimer=disclaimer
        )
        return content

    def generate_pdf(self, study_id: int) -> Report:
        study = self.study_repo.get_by_id(study_id)
        content = self.generate_report_content(study_id)
        
        # Mock PDF generation for now (we'll implement real one later)
        pdf_dir = settings.upload_path / "reports"
        pdf_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = pdf_dir / f"report_{study_id}_{uuid.uuid4().hex[:8]}.pdf"
        
        # Just write a dummy file for now
        with open(pdf_path, "wb") as f:
            f.write(b"%PDF-1.4\n%Mock PDF Content\n")
            
        report = Report(
            study_id=study_id,
            pdf_path=str(pdf_path),
            is_final=True,
            generated_at=datetime.now(timezone.utc)
        )
        return self.report_repo.create(report)

    def get_report(self, study_id: int, final_only: bool = False) -> Report:
        report = self.report_repo.get_by_study_id(study_id, is_final=True if final_only else None)
        if not report and not final_only:
            # If no report exists, but they asked for preliminary, we can mock it
            # In a real app we might not even save preliminary to DB, just return the content
            return self.generate_pdf(study_id) # Temp hack for demo
        elif not report:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Final report not generated yet")
        return report
