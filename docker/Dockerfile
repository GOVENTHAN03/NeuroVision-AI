# Multi-Stage Production Dockerfile for NeuroVision AI
FROM python:3.11-slim as base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# System dependencies for OpenCV & Medical Readers (DICOM / NIfTI)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . /app

EXPOSE 8000

# Launch FastAPI Uvicorn Server
CMD ["uvicorn", "medical_ai.backend.app:app", "--host", "0.0.0.0", "--port", "8000"]
