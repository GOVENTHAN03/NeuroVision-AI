"""Analysis repository."""

from typing import Optional, List
from sqlalchemy.orm import Session
from backend.app.models.analysis import AIAnalysis


class AnalysisRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, analysis_id: int) -> Optional[AIAnalysis]:
        return self.db.query(AIAnalysis).filter(AIAnalysis.id == analysis_id).first()

    def get_by_study_id(self, study_id: int) -> Optional[AIAnalysis]:
        # Get the most recent analysis for a study
        return self.db.query(AIAnalysis).filter(AIAnalysis.study_id == study_id).order_by(AIAnalysis.created_at.desc()).first()

    def create(self, analysis: AIAnalysis) -> AIAnalysis:
        self.db.add(analysis)
        self.db.commit()
        self.db.refresh(analysis)
        return analysis
