"""Auth service."""

from typing import Optional, Dict, Any
from sqlalchemy.orm import Session
from fastapi import HTTPException, status

from backend.app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse
from backend.app.repositories.doctor_repo import DoctorRepository
from backend.app.models.doctor import Doctor
from backend.app.core.security import verify_password, hash_password, create_access_token, create_refresh_token, decode_token


class AuthService:
    def __init__(self, db: Session):
        self.db = db
        self.repo = DoctorRepository(db)

    def login(self, request: LoginRequest) -> TokenResponse:
        doctor = self.repo.get_by_email(request.email)
        if not doctor or not verify_password(request.password, doctor.hashed_password):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Incorrect email or password"
            )
        
        access_token = create_access_token(data={"sub": str(doctor.id), "role": doctor.role})
        refresh_token = create_refresh_token(data={"sub": str(doctor.id)})
        
        return TokenResponse(access_token=access_token, refresh_token=refresh_token)

    def register(self, request: RegisterRequest) -> Doctor:
        if self.repo.get_by_email(request.email):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Email already registered"
            )
            
        doctor = Doctor(
            full_name=request.full_name,
            email=request.email,
            hashed_password=hash_password(request.password),
            license_number=request.license_number,
            role=request.role
        )
        return self.repo.create(doctor)

    def refresh_token(self, refresh_token: str) -> TokenResponse:
        payload = decode_token(refresh_token)
        if payload.get("type") != "refresh":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token type"
            )
            
        doctor_id = payload.get("sub")
        if not doctor_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token payload"
            )
            
        doctor = self.repo.get_by_id(int(doctor_id))
        if not doctor:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Doctor not found"
            )
            
        access_token = create_access_token(data={"sub": str(doctor.id), "role": doctor.role})
        new_refresh_token = create_refresh_token(data={"sub": str(doctor.id)})
        
        return TokenResponse(access_token=access_token, refresh_token=new_refresh_token)
