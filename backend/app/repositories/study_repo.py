"""Study repository."""

from typing import Optional, List, Tuple
from sqlalchemy.orm import Session
from backend.app.models.study import Study


class StudyRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, study_id: int) -> Optional[Study]:
        return self.db.query(Study).filter(Study.id == study_id).first()

    def create(self, study: Study) -> Study:
        self.db.add(study)
        self.db.commit()
        self.db.refresh(study)
        return study

    def update_status(self, study_id: int, status: str) -> Optional[Study]:
        study = self.get_by_id(study_id)
        if study:
            study.status = status
            self.db.commit()
            self.db.refresh(study)
        return study

    def list_studies(self, skip: int = 0, limit: int = 100, status: Optional[str] = None) -> Tuple[List[Study], int]:
        query = self.db.query(Study)
        if status:
            query = query.filter(Study.status == status)
        
        total = query.count()
        studies = query.order_by(Study.created_at.desc()).offset(skip).limit(limit).all()
        return studies, total
