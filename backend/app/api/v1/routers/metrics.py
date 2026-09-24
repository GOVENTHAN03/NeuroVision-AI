"""
Live Audit Metrics API Router for NeuroVision AI.
Provides real computed telemetry on safe abstention rates across processed studies.
"""

from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func

from backend.app.db.session import get_db
from backend.app.models.analysis import AIAnalysis

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get("/abstention-rate")
def get_abstention_metrics(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """
    Return the live computed safe abstention rate and breakdown across all analyzed studies.
    Replaces static marketing claims with honest, auditable operational metrics.
    """
    total_count = db.query(func.count(AIAnalysis.id)).scalar() or 0

    if total_count == 0:
        return {
            "status": "healthy",
            "total_analyses": 0,
            "abstained_count": 0,
            "reportable_count": 0,
            "abstention_rate_pct": 0.0,
            "reportable_rate_pct": 0.0,
            "breakdown": {
                "ABSTAINED_LOW_CONFIDENCE": 0,
                "ABSTAINED_INVALID_INPUT": 0,
                "ABSTAINED_IMPLAUSIBLE_FINDING": 0,
                "ABSTAINED_AMBIGUOUS": 0,
            },
            "note": "No studies analyzed yet.",
        }

    # Query all predicted_class values to compute breakdown
    all_analyses = db.query(AIAnalysis.predicted_class, AIAnalysis.confidence_tier).all()

    breakdown = {
        "ABSTAINED_LOW_CONFIDENCE": 0,
        "ABSTAINED_INVALID_INPUT": 0,
        "ABSTAINED_IMPLAUSIBLE_FINDING": 0,
        "ABSTAINED_AMBIGUOUS": 0,
    }

    abstained_count = 0
    reportable_count = 0

    for pred_class, tier in all_analyses:
        pred_upper = str(pred_class).upper()
        if "ABSTAINED" in pred_upper or "REJECTED" in pred_upper or tier == "inconclusive":
            abstained_count += 1
            if "LOW_CONFIDENCE" in pred_upper:
                breakdown["ABSTAINED_LOW_CONFIDENCE"] += 1
            elif "INVALID_INPUT" in pred_upper or "REJECTED" in pred_upper:
                breakdown["ABSTAINED_INVALID_INPUT"] += 1
            elif "IMPLAUSIBLE" in pred_upper or "ANATOMICALLY" in pred_upper:
                breakdown["ABSTAINED_IMPLAUSIBLE_FINDING"] += 1
            elif "AMBIGUOUS" in pred_upper:
                breakdown["ABSTAINED_AMBIGUOUS"] += 1
            else:
                breakdown["ABSTAINED_IMPLAUSIBLE_FINDING"] += 1
        else:
            reportable_count += 1

    rate_pct = round((abstained_count / total_count) * 100.0, 2)
    reportable_pct = round((reportable_count / total_count) * 100.0, 2)

    return {
        "status": "healthy",
        "total_analyses": total_count,
        "abstained_count": abstained_count,
        "reportable_count": reportable_count,
        "abstention_rate_pct": rate_pct,
        "reportable_rate_pct": reportable_pct,
        "breakdown": breakdown,
        "audit_policy": "NeuroVision Safe Abstention Engine v2.0 (Strict Post-Inference Gate)",
    }
