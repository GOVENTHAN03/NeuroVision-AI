# NeuroVision AI Documentation

Welcome to the NeuroVision AI documentation.

## Architecture

This project follows a Clean Architecture layout:
- **`frontend/`**: React application (Vite, TypeScript, Tailwind CSS, Zustand)
- **`backend/`**: FastAPI REST backend (SQLAlchemy ORM, PyJWT authentication)
- **`medical_ai/`**: Standalone AI core package for model training and inference
- **`database/`**: SQLite/PostgreSQL schema and seed scripts
- **`reports/`**: Jinja2 HTML templates for PDF report generation

## AI Core (`medical_ai/`)

The AI package is completely decoupled from the web backend.
Each model lives in `medical_ai/models/<model_name>/` and has its own `train.py` script.

To train a model manually:
```bash
cd medical_ai/models/ported_kaggle_cnn
python train.py
```

## Running Locally

1. Create `.env` from `config/.env.example`.
2. Seed the DB: `python database/seed/seed_data.py`
3. Run with Docker:
   ```bash
   docker-compose -f docker/docker-compose.dev.yml up --build
   ```

## Production

The production deployment uses `docker-compose.yml` which provisions a PostgreSQL database, a multi-worker Uvicorn backend, and an Nginx reverse proxy serving the compiled React static files.
