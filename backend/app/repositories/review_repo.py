"""Doctor Review repository."""

from typing import Optional
from sqlalchemy.orm import Session
from backend.app.models.review import DoctorReview


class ReviewRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, review_id: int) -> Optional[DoctorReview]:
        return self.db.query(DoctorReview).filter(DoctorReview.id == review_id).first()

    def get_by_study_id(self, study_id: int) -> Optional[DoctorReview]:
        return self.db.query(DoctorReview).filter(DoctorReview.study_id == study_id).order_by(DoctorReview.id.desc()).first()

    def create_or_update(self, study_id: int, doctor_id: int, **kwargs) -> DoctorReview:
        review = self.get_by_study_id(study_id)
        if review:
            for key, value in kwargs.items():
                setattr(review, key, value)
            if review.doctor_id != doctor_id:
                review.doctor_id = doctor_id
        else:
            review = DoctorReview(study_id=study_id, doctor_id=doctor_id, **kwargs)
            self.db.add(review)
            
        self.db.commit()
        self.db.refresh(review)
        return review
