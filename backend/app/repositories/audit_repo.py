"""Audit Log repository."""

from sqlalchemy.orm import Session
from backend.app.models.audit_log import AuditLog
import json
from typing import Any, Dict, Optional


class AuditRepository:
    def __init__(self, db: Session):
        self.db = db

    def log_action(self, actor_id: int, action: str, entity_type: str, entity_id: int, details: Optional[Dict[str, Any]] = None) -> AuditLog:
        log_entry = AuditLog(
            actor_id=actor_id,
            action=action,
            entity_type=entity_type,
            entity_id=entity_id,
            details=json.dumps(details) if details else None
        )
        self.db.add(log_entry)
        self.db.commit()
        self.db.refresh(log_entry)
        return log_entry
