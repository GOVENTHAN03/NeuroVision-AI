"""
Single-entry launcher for NeuroVision AI.

Runs the unified FastAPI application (API + model registry + real inference +
built React SPA) on one port. Start with:

    python server.py

The port comes from backend.app.core.config (default 8000).
"""

import os

# The host environment may export DEBUG=<non-bool>; force a valid boolean
# before the pydantic-settings config is instantiated.
os.environ["DEBUG"] = "true"
if "PORT" not in os.environ:
    os.environ["PORT"] = "8000"

# Prevent models from triggering multi-GB HuggingFace downloads at runtime
# (which can exhaust disk/memory and abort the process). Models that need
# remote weights will fail fast and fall back to their local behaviour.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from backend.app.main import app
import uvicorn
from backend.app.core.config import settings

if __name__ == "__main__":
    uvicorn.run(app, host=settings.HOST, port=settings.PORT, reload=False)
