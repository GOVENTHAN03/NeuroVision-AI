"""Doctor ORM model — registered clinicians who can upload, review, and approve."""

from sqlalchemy import Column, Integer, String, DateTime, func
from backend.app.db.base import Base


class Doctor(Base):
    __tablename__ = "doctors"

    id = Column(Integer, primary_key=True, autoincrement=True)
    full_name = Column(String, nullable=False)
    email = Column(String, unique=True, nullable=False, index=True)
    hashed_password = Column(String, nullable=False)
    license_number = Column(String, nullable=True)
    role = Column(String, nullable=False, default="doctor")  # 'doctor' | 'admin'
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return f"<Doctor id={self.id} email={self.email} role={self.role}>"
