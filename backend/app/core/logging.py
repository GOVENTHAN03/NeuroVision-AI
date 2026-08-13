"""
Structured JSON logging with request-ID tracing.
Every log entry includes a request_id so a doctor's action is traceable end-to-end.
"""

import logging
import sys
import json
import uuid
from contextvars import ContextVar

# Context variable for request-scoped tracing
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="NO_REQUEST")


class JSONFormatter(logging.Formatter):
    """Formats log records as structured JSON for observability."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_ctx.get("NO_REQUEST"),
        }
        if record.exc_info and record.exc_info[0] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


def setup_logging(debug: bool = False) -> None:
    """Configure application-wide structured logging."""
    level = logging.DEBUG if debug else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())

    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Quieten noisy libraries
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING if not debug else logging.INFO)


def generate_request_id() -> str:
    """Generate a new unique request ID."""
    return str(uuid.uuid4())[:8]
