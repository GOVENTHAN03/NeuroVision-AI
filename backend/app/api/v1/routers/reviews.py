"""Reviews API router."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from backend.app.schemas.review import ReviewUpdate, ApproveRequest, ReviewResponse
from backend.app.services.review_service import ReviewService
from backend.app.db.session import get_db
from backend.app.core.security import get_current_doctor
from backend.app.models.doctor import Doctor

router = APIRouter(prefix="/studies", tags=["reviews"])


@router.patch("/{study_id}/review", response_model=ReviewResponse)
def update_review(
    study_id: int,
    request: ReviewUpdate,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Save doctor's edits and notes (draft mode, not final)."""
    service = ReviewService(db)
    return service.update_review(current_doctor, study_id, request)


@router.post("/{study_id}/approve", response_model=ReviewResponse)
def approve_review(
    study_id: int,
    request: ApproveRequest,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Approve the study with a final diagnosis, locking it and triggering final report generation."""
    service = ReviewService(db)
    return service.approve_review(current_doctor, study_id, request)


@router.get("/{study_id}/review", response_model=ReviewResponse)
def get_review(
    study_id: int,
    db: Session = Depends(get_db),
    current_doctor: Doctor = Depends(get_current_doctor)
):
    """Get the current review status/data for a study."""
    service = ReviewService(db)
    return service.get_review(study_id)
