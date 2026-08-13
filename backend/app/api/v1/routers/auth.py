"""Auth API router."""

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from backend.app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse, DoctorResponse, RefreshRequest
from backend.app.services.auth_service import AuthService
from backend.app.db.session import get_db
from backend.app.core.security import get_current_doctor
from backend.app.models.doctor import Doctor

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login", response_model=TokenResponse)
def login(request: LoginRequest, db: Session = Depends(get_db)):
    """Authenticate doctor and return JWT tokens."""
    service = AuthService(db)
    return service.login(request)


@router.post("/register", response_model=DoctorResponse, status_code=status.HTTP_201_CREATED)
def register(request: RegisterRequest, db: Session = Depends(get_db)):
    """Register a new doctor account."""
    service = AuthService(db)
    return service.register(request)


@router.post("/refresh", response_model=TokenResponse)
def refresh_token(request: RefreshRequest, db: Session = Depends(get_db)):
    """Refresh access token using a valid refresh token."""
    service = AuthService(db)
    return service.refresh_token(request.refresh_token)


@router.get("/me", response_model=DoctorResponse)
def get_me(current_doctor: Doctor = Depends(get_current_doctor)):
    """Get current authenticated doctor profile."""
    return current_doctor
