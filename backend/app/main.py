"""
FastAPI application entry point for NeuroVision AI.

Combines every backend component on a single port:
  * Clinical API        -> /api/v1/*  (auth, studies, analyses, reviews, reports)
  * Model registry API  -> /api/v1/models/*   (real registered models)
  * Inference API       -> /api/v1/inference/* (real model.predict calls)
  * Frontend SPA        -> /  (built single-file React app from frontend/dist)
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from contextlib import asynccontextmanager
import logging

from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.db.session import init_db
from backend.app.api.v1.routers import auth, studies, analyses, reviews, reports, metrics
from backend.app.routes.models import router as models_router
from backend.app.routes.inference import router as inference_router

logger = logging.getLogger(__name__)


# Path to the built single-file frontend (vite-plugin-singlefile output).
_DIST_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "frontend", "dist")
)
_INDEX_HTML = os.path.join(_DIST_DIR, "index.html")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifecycle hook for startup and shutdown events."""
    setup_logging(debug=settings.DEBUG)
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    init_db()
    if os.path.exists(_INDEX_HTML):
        logger.info(f"Serving frontend SPA from {_INDEX_HTML}")
    else:
        logger.warning(f"Frontend build not found at {_INDEX_HTML} (run `npm run build` in frontend/)")
    yield
    logger.info(f"Shutting down {settings.APP_NAME}")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Medical AI Clinical Decision Support System",
    lifespan=lifespan,
)

# CORS Middleware (same-origin in production; permissive for local dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Clinical API routers
app.include_router(auth.router, prefix="/api/v1")
app.include_router(studies.router, prefix="/api/v1")
app.include_router(analyses.router, prefix="/api/v1")
app.include_router(reviews.router, prefix="/api/v1")
app.include_router(reports.router, prefix="/api/v1")
app.include_router(metrics.router, prefix="/api/v1")

# Real model-registry + inference routers
app.include_router(models_router, prefix="/api/v1")
app.include_router(inference_router, prefix="/api/v1")



@app.get("/health")
def health_check():
    return {"status": "ok", "version": settings.APP_VERSION}


@app.get("/")
def read_root():
    if os.path.exists(_INDEX_HTML):
        return FileResponse(_INDEX_HTML)
    return {
        "message": "NeuroVision AI API",
        "docs": "/docs",
        "note": "Frontend build not found — run `npm run build` in frontend/.",
    }


@app.get("/{full_path:path}")
def spa_fallback(full_path: str):
    """Serve the SPA for any non-API client-side route."""
    if full_path.startswith("api"):
        raise HTTPException(status_code=404, detail="Not found")
    if os.path.exists(_INDEX_HTML):
        return FileResponse(_INDEX_HTML)
    raise HTTPException(status_code=404, detail="Not found")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host="0.0.0.0", port=settings.PORT, reload=False)
