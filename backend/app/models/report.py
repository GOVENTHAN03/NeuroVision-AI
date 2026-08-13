"""Report ORM model — generated clinical reports (preliminary and final PDF)."""

from sqlalchemy import Column, Integer, String, Boolean, DateTime, ForeignKey, func
from backend.app.db.base import Base


class Report(Base):
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False, index=True)
    pdf_path = Column(String, nullable=True)
    is_final = Column(Boolean, nullable=False, default=False)
    generated_at = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return f"<Report id={self.id} study={self.study_id} final={self.is_final}>"
