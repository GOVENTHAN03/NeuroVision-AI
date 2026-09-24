"""
Main FastAPI application for NeuroVision AI backend.
Mounts model switching routes and provides inference endpoints.
"""

from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional, Any
import uvicorn

# Import routes
from app.routes import models, inference

app = FastAPI(
    title="NeuroVision AI API",
    description="Medical AI platform with model switching capabilities",
    version="1.0.0",
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(models.app_router, prefix="/api")
app.include_router(inference.app_router, prefix="/api")

# Health check
@app.get("/health")
async def health():
    return {"status": "healthy", "service": "neurovision-ai"}

# Root endpoint
@app.get("/")
async def root():
    return {"message": "NeuroVision AI Backend API"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=5000)