"""Review service."""

from datetime import datetime, timezone
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from backend.app.schemas.review import ReviewUpdate, ApproveRequest
from backend.app.repositories.review_repo import ReviewRepository
from backend.app.repositories.study_repo import StudyRepository
from backend.app.repositories.audit_repo import AuditRepository
from backend.app.models.review import DoctorReview
from backend.app.models.doctor import Doctor


class ReviewService:
    def __init__(self, db: Session):
        self.db = db
        self.review_repo = ReviewRepository(db)
        self.study_repo = StudyRepository(db)
        self.audit_repo = AuditRepository(db)

    def update_review(self, doctor: Doctor, study_id: int, data: ReviewUpdate) -> DoctorReview:
        study = self.study_repo.get_by_id(study_id)
        if not study:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")

        review = self.review_repo.create_or_update(
            study_id=study.id,
            doctor_id=doctor.id,
            edited_finding=data.edited_finding,
            doctor_notes=data.doctor_notes
        )
        
        self.study_repo.update_status(study.id, "reviewed")
        self.audit_repo.log_action(doctor.id, "review.update", "study", study.id)
        
        return review

    def approve_review(self, doctor: Doctor, study_id: int, data: ApproveRequest) -> DoctorReview:
        study = self.study_repo.get_by_id(study_id)
        if not study:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Study not found")

        review = self.review_repo.create_or_update(
            study_id=study.id,
            doctor_id=doctor.id,
            final_diagnosis=data.final_diagnosis,
            approved_at=datetime.now(timezone.utc)
        )
        
        self.study_repo.update_status(study.id, "finalized")
        self.audit_repo.log_action(doctor.id, "review.approve", "study", study.id)
        
        # We would also trigger final PDF report generation here
        
        return review

    def get_review(self, study_id: int) -> DoctorReview:
        review = self.review_repo.get_by_study_id(study_id)
        if not review:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review not found for this study")
        return review
