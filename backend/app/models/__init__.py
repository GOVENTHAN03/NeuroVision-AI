"""ORM models package — import all models so SQLAlchemy knows about them."""

from backend.app.models.doctor import Doctor
from backend.app.models.patient import Patient
from backend.app.models.study import Study
from backend.app.models.analysis import AIAnalysis
from backend.app.models.review import DoctorReview
from backend.app.models.report import Report
from backend.app.models.audit_log import AuditLog

__all__ = [
    "Doctor", "Patient", "Study", "AIAnalysis",
    "DoctorReview", "Report", "AuditLog",
]
