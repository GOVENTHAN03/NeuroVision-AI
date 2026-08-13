"""Analysis service."""

import json
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from backend.app.schemas.analysis import AnalysisTriggerRequest
from backend.app.repositories.analysis_repo import AnalysisRepository
from backend.app.repositories.study_repo import StudyRepository
from backend.app.repositories.audit_repo import AuditRepository
from backend.app.models.analysis import AIAnalysis
from backend.app.core.config import settings
from backend.app.models.doctor import Doctor

# Import will be available after Phase 4 is implemented
# from medical_ai.inference.pipeline import run_pipeline


class AnalysisService:
    def __init__(self, db: Session):
        self.db = db
        self.analysis_repo = AnalysisRepository(db)
        self.study_repo = StudyRepository(db)
        self.audit_repo = AuditRepository(db)

    def run_analysis(self, doctor: Doctor, study_id: int, request: AnalysisTriggerRequest) -> AIAnalysis:
        study = self.study_repo.get_by_id(study_id)
        if not study:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")

        self.study_repo.update_status(study.id, "processing")
        
        try:
            # TODO: Call actual medical_ai pipeline (Phase 4)
            # result = run_pipeline(study.image_path, model_name=request.model_name or settings.ACTIVE_CLASSIFIER)
            
            # Mock result for now
            mock_score = 0.92
            tier = settings.get_confidence_tier(mock_score)
            
            analysis = AIAnalysis(
                study_id=study.id,
                model_name=request.model_name or settings.ACTIVE_CLASSIFIER,
                model_version="v1.0",
                predicted_class="glioma",
                confidence_score=mock_score,
                confidence_tier=tier,
                raw_probabilities=json.dumps({"glioma": 0.92, "normal": 0.08}),
                inference_time_ms=124.5
            )
            analysis = self.analysis_repo.create(analysis)
            
            self.study_repo.update_status(study.id, "analyzed")
            self.audit_repo.log_action(doctor.id, "analysis.run", "study", study.id, {"analysis_id": analysis.id})
            
            return analysis
            
        except Exception as e:
            self.study_repo.update_status(study.id, "uploaded")
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=f"Analysis failed: {str(e)}")

    def get_analysis(self, study_id: int) -> AIAnalysis:
        analysis = self.analysis_repo.get_by_study_id(study_id)
        if not analysis:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found for this study")
        return analysis
