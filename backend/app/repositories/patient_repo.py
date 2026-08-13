"""Patient repository."""

from typing import Optional
from sqlalchemy.orm import Session
from backend.app.models.patient import Patient


class PatientRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, patient_id: int) -> Optional[Patient]:
        return self.db.query(Patient).filter(Patient.id == patient_id).first()

    def get_by_code(self, patient_code: str) -> Optional[Patient]:
        return self.db.query(Patient).filter(Patient.patient_code == patient_code).first()

    def create(self, patient: Patient) -> Patient:
        self.db.add(patient)
        self.db.commit()
        self.db.refresh(patient)
        return patient

    def get_or_create(self, patient_code: str) -> Patient:
        patient = self.get_by_code(patient_code)
        if not patient:
            patient = self.create(Patient(patient_code=patient_code))
        return patient
