"""Report repository."""

from typing import Optional
from sqlalchemy.orm import Session
from backend.app.models.report import Report


class ReportRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, report_id: int) -> Optional[Report]:
        return self.db.query(Report).filter(Report.id == report_id).first()

    def get_by_study_id(self, study_id: int, is_final: Optional[bool] = None) -> Optional[Report]:
        query = self.db.query(Report).filter(Report.study_id == study_id)
        if is_final is not None:
            query = query.filter(Report.is_final == is_final)
        return query.order_by(Report.id.desc()).first()

    def create(self, report: Report) -> Report:
        self.db.add(report)
        self.db.commit()
        self.db.refresh(report)
        return report
