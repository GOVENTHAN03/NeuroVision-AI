FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt
# Additional install for ML dependencies (would be in medical_ai package setup)
RUN pip install --no-cache-dir torch torchvision torchaudio opencv-python pydicom nibabel

# Copy source code
COPY backend /app/backend
COPY medical_ai /app/medical_ai
COPY config /app/config
COPY database /app/database
COPY reports /app/reports
COPY weights /app/weights

ENV PYTHONPATH=/app
ENV HOST=0.0.0.0
ENV PORT=8000

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
