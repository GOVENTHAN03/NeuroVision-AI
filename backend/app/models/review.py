"""Doctor Review ORM model — doctor's edits, notes, and final diagnosis on a study."""

from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, func
from backend.app.db.base import Base


class DoctorReview(Base):
    __tablename__ = "doctor_reviews"

    id = Column(Integer, primary_key=True, autoincrement=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False, index=True)
    doctor_id = Column(Integer, ForeignKey("doctors.id"), nullable=False)
    edited_finding = Column(String, nullable=True)    # Doctor's corrected finding
    doctor_notes = Column(String, nullable=True)
    final_diagnosis = Column(String, nullable=True)   # Only the doctor's word goes here
    approved_at = Column(DateTime, nullable=True)

    def __repr__(self) -> str:
        return f"<DoctorReview id={self.id} study={self.study_id} approved={self.approved_at is not None}>"
