"""Audit Log ORM model — immutable record of every state-changing action."""

from sqlalchemy import Column, Integer, String, DateTime, func
from backend.app.db.base import Base


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    actor_id = Column(Integer, nullable=False, index=True)
    action = Column(String, nullable=False)        # 'study.upload' | 'analysis.run' | 'report.approve'
    entity_type = Column(String, nullable=False)
    entity_id = Column(Integer, nullable=False)
    details = Column(String, nullable=True)         # Optional JSON context
    timestamp = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return f"<AuditLog id={self.id} action={self.action} entity={self.entity_type}:{self.entity_id}>"
