"""AI Analysis ORM model — stores the result of running the AI pipeline on a study."""

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, func
from backend.app.db.base import Base


class AIAnalysis(Base):
    __tablename__ = "ai_analyses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    study_id = Column(Integer, ForeignKey("studies.id"), nullable=False, index=True)
    model_name = Column(String, nullable=False)       # e.g. 'efficientnet_b0'
    model_version = Column(String, nullable=False)     # checkpoint hash/tag
    predicted_class = Column(String, nullable=False)   # glioma | meningioma | pituitary | normal
    confidence_score = Column(Float, nullable=False)
    confidence_tier = Column(String, nullable=False)   # high | medium | low | inconclusive
    raw_probabilities = Column(String, nullable=False)  # JSON string
    gradcam_path = Column(String, nullable=True)
    inference_time_ms = Column(Float, nullable=True)
    created_at = Column(DateTime, server_default=func.now())

    def __repr__(self) -> str:
        return (
            f"<AIAnalysis id={self.id} study={self.study_id} "
            f"class={self.predicted_class} tier={self.confidence_tier}>"
        )
