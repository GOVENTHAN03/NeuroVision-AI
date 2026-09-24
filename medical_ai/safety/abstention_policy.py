"""
Safe-Abstention Policy for NeuroVision AI.

Single source of truth defining when the clinical system must abstain from
emitting an automated diagnostic classification.

Abstention Triggers:
1. Failed input validation (multi-panel composite, color photo, document/UI screenshot) -> ABSTAINED_INVALID_INPUT
2. Failed plausibility checks (impossible diameter > 250mm, volume > 1500 cm³, coverage > 90%, SNR < 5.0 dB) -> ABSTAINED_IMPLAUSIBLE_FINDING
3. Sub-threshold model confidence (< 60% default) -> ABSTAINED_LOW_CONFIDENCE
4. Ambiguous class separation (|p1 - p2| < 10 percentage points) -> ABSTAINED_AMBIGUOUS
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class AbstentionStatus(str, Enum):
    REPORTABLE = "REPORTABLE"
    ABSTAINED_LOW_CONFIDENCE = "ABSTAINED_LOW_CONFIDENCE"
    ABSTAINED_INVALID_INPUT = "ABSTAINED_INVALID_INPUT"
    ABSTAINED_IMPLAUSIBLE_FINDING = "ABSTAINED_IMPLAUSIBLE_FINDING"
    ABSTAINED_AMBIGUOUS = "ABSTAINED_AMBIGUOUS"


def evaluate_abstention(
    scan_validation: Optional[Dict[str, Any]] = None,
    plausibility_check: Optional[Dict[str, Any]] = None,
    model_confidence: Optional[float] = None,
    probabilities: Optional[Dict[str, float]] = None,
    min_confidence_threshold: float = 0.60,
    ambiguity_delta_threshold: float = 0.10,
) -> Dict[str, Any]:
    """
    Evaluate whether an AI prediction should be safely abstained from clinical reporting.

    Parameters:
    - scan_validation: output dict from validate_scan()
    - plausibility_check: output dict from check_plausibility()
    - model_confidence: top prediction confidence (0.0 to 1.0)
    - probabilities: dictionary of class -> probability
    - min_confidence_threshold: minimum confidence to allow report (default 0.60 / 60%)
    - ambiguity_delta_threshold: minimum gap between top 2 classes (default 0.10 / 10%)

    Returns:
    {
        "should_abstain": bool,
        "status": AbstentionStatus,
        "status_str": str,
        "reason": str | None,
        "details": dict,
        "is_reportable": bool
    }
    """
    # ── Check 1: Input Validation Gate ──
    if scan_validation is not None and not scan_validation.get("valid", True):
        reason_str = scan_validation.get("reason") or "INVALID_SCAN_INPUT"
        return {
            "should_abstain": True,
            "status": AbstentionStatus.ABSTAINED_INVALID_INPUT,
            "status_str": AbstentionStatus.ABSTAINED_INVALID_INPUT.value,
            "reason": f"Input validation failed: {reason_str}",
            "details": {
                "trigger": "input_validation",
                "validation_result": scan_validation,
            },
            "is_reportable": False,
        }

    # ── Check 2: Physical & Quality Plausibility Gate ──
    if plausibility_check is not None and not plausibility_check.get("passed", True):
        plaus_status = plausibility_check.get("final_status") or "IMPLAUSIBLE_FINDING"
        flags = plausibility_check.get("flags") or []
        flags_str = ", ".join(flags) if flags else plaus_status
        return {
            "should_abstain": True,
            "status": AbstentionStatus.ABSTAINED_IMPLAUSIBLE_FINDING,
            "status_str": AbstentionStatus.ABSTAINED_IMPLAUSIBLE_FINDING.value,
            "reason": f"Plausibility check failed ({plaus_status}): {flags_str}",
            "details": {
                "trigger": "plausibility_check",
                "plausibility_result": plausibility_check,
            },
            "is_reportable": False,
        }

    # Normalize model confidence
    conf = model_confidence if model_confidence is not None else 0.0
    if conf > 1.0:
        conf = conf / 100.0

    # ── Check 3: Minimum Confidence Threshold Gate ──
    if conf < min_confidence_threshold:
        return {
            "should_abstain": True,
            "status": AbstentionStatus.ABSTAINED_LOW_CONFIDENCE,
            "status_str": AbstentionStatus.ABSTAINED_LOW_CONFIDENCE.value,
            "reason": (
                f"Model certainty ({conf * 100:.1f}%) is below the safe clinical threshold "
                f"({min_confidence_threshold * 100:.1f}%)."
            ),
            "details": {
                "trigger": "low_confidence",
                "confidence": conf,
                "threshold": min_confidence_threshold,
            },
            "is_reportable": False,
        }

    # ── Check 4: Ambiguous Class Separation Gate ──
    if probabilities and len(probabilities) >= 2:
        sorted_probs = sorted(
            [float(p) for p in probabilities.values()], reverse=True
        )
        if len(sorted_probs) >= 2:
            p1, p2 = sorted_probs[0], sorted_probs[1]
            if p1 > 1.0:
                p1 /= 100.0
            if p2 > 1.0:
                p2 /= 100.0

            delta = p1 - p2
            if delta < ambiguity_delta_threshold:
                # Find top 2 class names
                sorted_items = sorted(
                    probabilities.items(), key=lambda item: float(item[1]), reverse=True
                )
                c1_name = sorted_items[0][0]
                c2_name = sorted_items[1][0]
                return {
                    "should_abstain": True,
                    "status": AbstentionStatus.ABSTAINED_AMBIGUOUS,
                    "status_str": AbstentionStatus.ABSTAINED_AMBIGUOUS.value,
                    "reason": (
                        f"Ambiguous prediction margin ({delta * 100:.1f}% gap between "
                        f"'{c1_name}' [{p1 * 100:.1f}%] and '{c2_name}' [{p2 * 100:.1f}%]). "
                        f"Safe threshold requires >= {ambiguity_delta_threshold * 100:.0f}% separation."
                    ),
                    "details": {
                        "trigger": "ambiguous_separation",
                        "top_class_1": c1_name,
                        "top_class_2": c2_name,
                        "delta": delta,
                        "threshold": ambiguity_delta_threshold,
                    },
                    "is_reportable": False,
                }

    # ── All checks passed: finding is safe to report ──
    return {
        "should_abstain": False,
        "status": AbstentionStatus.REPORTABLE,
        "status_str": AbstentionStatus.REPORTABLE.value,
        "reason": None,
        "details": {
            "confidence": conf,
            "verified": True,
        },
        "is_reportable": True,
    }
