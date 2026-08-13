"""Pydantic schemas for authentication requests and responses."""

from pydantic import BaseModel, EmailStr, Field
from typing import Optional


class LoginRequest(BaseModel):
    email: str = Field(..., description="Doctor's registered email")
    password: str = Field(..., min_length=6, description="Account password")


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, description="Doctor's full name")
    email: str = Field(..., description="Institutional email address")
    password: str = Field(..., min_length=6, description="Password (min 6 chars)")
    license_number: Optional[str] = None
    role: str = Field(default="doctor", description="Role: 'doctor' or 'admin'")


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class DoctorResponse(BaseModel):
    id: int
    full_name: str
    email: str
    role: str
    license_number: Optional[str] = None

    class Config:
        from_attributes = True


class RefreshRequest(BaseModel):
    refresh_token: str
