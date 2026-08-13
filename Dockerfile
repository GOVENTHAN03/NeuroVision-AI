# Stage 1: Build the React Frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend_react

# Copy frontend configuration and dependencies
COPY medical_ai/frontend_react/package.json medical_ai/frontend_react/package-lock.json* ./
RUN npm install

# Copy frontend source code and build
COPY medical_ai/frontend_react/ .
RUN npm run build

# Stage 2: Production Python Backend Environment
FROM python:3.11-slim AS backend-production
WORKDIR /app

# Install system dependencies required for OpenCV, PyTorch, and general build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy backend dependencies and install them
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire backend application structure
COPY medical_ai /app/medical_ai
COPY weights /app/weights

# Copy the compiled React application from the builder stage
# We place it exactly where app.py expects it: medical_ai/frontend_react/dist
COPY --from=frontend-builder /app/frontend_react/dist /app/medical_ai/frontend_react/dist

# Ensure the database directory exists
RUN mkdir -p /app/medical_ai/database

# Expose the port Gunicorn will listen on
EXPOSE 8000

# Set environment variables for production
ENV PYTHONPATH=/app
ENV PORT=8000
ENV HOST=0.0.0.0

# Start Gunicorn with Uvicorn workers
CMD ["gunicorn", "medical_ai.backend.app:app", "-w", "4", "-k", "uvicorn.workers.UvicornWorker", "-b", "0.0.0.0:8000", "--access-logfile", "-", "--error-logfile", "-"]
