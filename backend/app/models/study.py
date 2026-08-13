"""Study ORM model — an uploaded medical image linked to a patient and uploading doctor."""

from sqlalchemy import Column, Integer, String, DateTime, ForeignKey, func
from backend.app.db.base import Base


class Study(Base):
    __tablename__ = "studies"

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patients.id"), nullable=False, index=True)
    doctor_id = Column(Integer, ForeignKey("doctors.id"), nullable=False, index=True)
    image_path = Column(String, nullable=False)
    modality = Column(String, nullable=False, default="MRI")  # 'MRI' | 'CT' | 'XR'
    status = Column(String, nullable=False, default="uploaded", index=True)
    # Status flow: uploaded → processing → analyzed → reviewed → finalized
    upload_date = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return f"<Study id={self.id} patient={self.patient_id} status={self.status}>"
