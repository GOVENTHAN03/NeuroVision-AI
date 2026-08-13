"""Patient ORM model — pseudonymous patient records."""

from sqlalchemy import Column, Integer, String, DateTime, func
from backend.app.db.base import Base


class Patient(Base):
    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_code = Column(String, unique=True, nullable=False, index=True)
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return f"<Patient id={self.id} code={self.patient_code}>"
