"""
Post-Inference Plausibility Validator & Safe Abstention Engine for NeuroVision AI.

Enforces:
1. Physical / Anatomical Bounds:
   - Max lesion diameter (1mm <= diameter <= 250mm).
   - Lesion volume (volume <= 1500 cm³ max cranial cavity).
   - Lesion coverage (coverage <= 90% to prevent full-frame segmentation artifacts).
2. Scan Quality Metrics:
   - Signal-to-Noise Ratio (SNR >= 5.0 dB).
   - Contrast Index (Contrast >= 10.0%).
3. Confidence Cross-Calibration (Safe Abstention):
   - If confidence > 75% while physical or quality constraints fail,
     force override to SAFE_ABSTENTION_TRIGGERED and suppress raw confidence.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Union


def _extract_metric_float(val: Any) -> Optional[float]:
    """Helper to extract a float from numbers or formatted strings (e.g. '18.2 dB', '45.1%')."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        # Extract first floating point or int number in string
        match = re.search(r"[-+]?\d*\.?\d+", val)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                return None
    return None


def check_plausibility(finding_result: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate that an AI model output is physically, anatomically,
    and statistically plausible before report compilation.

    Parameters:
    finding_result: Dict containing metrics such as:
      - max_diameter_mm: float / int
      - lesion_volume_cm3: float / int
      - lesion_coverage_percent / 'Lesion Coverage': float / str
      - snr / 'SNR': float / str (dB)
      - contrast_index / 'Contrast Index': float / str (%)
      - confidence / certainty: float (0.0 to 1.0)
      - prediction: str

    Returns:
    {
      "passed": bool,
      "flags": list[str],
      "final_status": str,  # "REPORTABLE" | "INCONCLUSIVE_LOW_QUALITY" |
                            # "SAFE_ABSTENTION_TRIGGERED" | "ANATOMICALLY_IMPOSSIBLE"
      "override_applied": bool,
      "confidence_display": str | None,
      "is_reportable": bool,
      "details": dict
    }
    """
    flags: List[str] = []
    details: Dict[str, Any] = {}

    # 1. Extract Metrics
    metrics_dict = finding_result.get("metrics") or {}

    # Max Diameter (mm)
    diameter = _extract_metric_float(finding_result.get("max_diameter_mm"))
    if diameter is None:
        diameter = _extract_metric_float(metrics_dict.get("Max Diameter"))
    if diameter is None:
        diameter = _extract_metric_float(finding_result.get("diameter_mm"))

    # Lesion Volume (cm³)
    volume = _extract_metric_float(finding_result.get("lesion_volume_cm3"))
    if volume is None:
        volume = _extract_metric_float(metrics_dict.get("Lesion Volume"))
    if volume is None:
        volume = _extract_metric_float(finding_result.get("volume_cm3"))

    # Lesion Coverage (%)
    coverage = _extract_metric_float(finding_result.get("lesion_coverage_percent"))
    if coverage is None:
        coverage = _extract_metric_float(metrics_dict.get("Lesion Coverage"))
    if coverage is None:
        cov_ratio = _extract_metric_float(finding_result.get("lesion_ratio"))
        if cov_ratio is not None:
            coverage = cov_ratio * 100.0 if cov_ratio <= 1.0 else cov_ratio

    # SNR (dB)
    snr = _extract_metric_float(finding_result.get("snr"))
    if snr is None:
        snr = _extract_metric_float(finding_result.get("snr_val"))
    if snr is None:
        snr = _extract_metric_float(metrics_dict.get("SNR"))

    # Contrast Index (%)
    contrast = _extract_metric_float(finding_result.get("contrast_index"))
    if contrast is None:
        contrast = _extract_metric_float(finding_result.get("contrast"))
    if contrast is None:
        contrast = _extract_metric_float(metrics_dict.get("Contrast Index"))

    # Model Confidence (0.0 to 1.0)
    conf = _extract_metric_float(finding_result.get("confidence"))
    if conf is None:
        conf = _extract_metric_float(finding_result.get("certainty"))
    if conf is None:
        conf = 0.5
    # Normalize if given as percentage 0-100
    if conf > 1.0:
        conf = conf / 100.0

    details["extracted"] = {
        "max_diameter_mm": diameter,
        "lesion_volume_cm3": volume,
        "lesion_coverage_percent": coverage,
        "snr_db": snr,
        "contrast_index_percent": contrast,
        "confidence": conf,
    }

    # ── Check 1: Hard Physical / Anatomical Bounds ──
    has_physical_failure = False

    if diameter is not None and diameter > 0.0:
        # Normal human skull width is ~150-200mm, max outer cranial extent ~250mm
        if diameter < 1.0 or diameter > 250.0:
            flags.append("ANATOMICALLY_IMPOSSIBLE_DIAMETER")
            has_physical_failure = True
            details["diameter_error"] = f"Diameter {diameter:.1f}mm is outside plausible range [1.0mm, 250.0mm]"

    if volume is not None and volume > 0.0:
        # Max adult human total intracranial volume is ~1400-1500 cm³
        if volume > 1500.0:
            flags.append("ANATOMICALLY_IMPOSSIBLE_VOLUME")
            has_physical_failure = True
            details["volume_error"] = f"Volume {volume:.1f} cm³ exceeds cranial cavity capacity (1500 cm³)"

    if coverage is not None:
        # Near-total field coverage > 90% is a segmentation threshold failure / artifact
        if coverage > 90.0:
            flags.append("EXCESSIVE_COVERAGE_ARTIFACT")
            has_physical_failure = True
            details["coverage_error"] = f"Lesion coverage {coverage:.1f}% exceeds 90% anatomical maximum"

    # ── Check 2: Scan Quality Thresholds ──
    has_quality_failure = False

    if snr is not None and snr < 5.0:
        flags.append("LOW_SNR")
        has_quality_failure = True
        details["snr_error"] = f"SNR {snr:.1f} dB is below minimum diagnostic threshold (5.0 dB)"

    if contrast is not None and contrast < 10.0:
        flags.append("LOW_CONTRAST_REVIEW_REQUIRED")
        details["contrast_warning"] = f"Contrast index {contrast:.1f}% is below recommended clarity (10.0%)"

    # ── Check 3: Confidence Cross-Calibration & Safe Abstention ──
    # If any physical or scan quality check fails, the finding is invalid.
    any_check_failed = has_physical_failure or has_quality_failure

    override_applied = False
    confidence_display: Optional[str] = None

    if not any_check_failed:
        final_status = "REPORTABLE"
        passed = True
        is_reportable = True
    else:
        passed = False
        is_reportable = False

        # High confidence on bad/impossible data -> Contradiction / Hallucination Risk!
        # Trigger Safe Abstention
        if conf > 0.75:
            final_status = "SAFE_ABSTENTION_TRIGGERED"
            flags.append("SAFE_ABSTENTION_TRIGGERED")
            confidence_display = "Not Reportable — Manual Review Required"
            override_applied = True
            details["safe_abstention_reason"] = (
                f"High confidence ({conf*100:.1f}%) emitted on invalid/degraded input data. "
                "Output suppressed to prevent diagnostic hallucination."
            )
        elif has_quality_failure:
            final_status = "INCONCLUSIVE_LOW_QUALITY"
        elif has_physical_failure:
            final_status = "ANATOMICALLY_IMPOSSIBLE"
        else:
            final_status = "INCONCLUSIVE_LOW_QUALITY"


    return {
        "passed": passed,
        "flags": list(dict.fromkeys(flags)),  # Deduplicate preserving order
        "final_status": final_status,
        "override_applied": override_applied,
        "confidence_display": confidence_display,
        "is_reportable": is_reportable,
        "details": details,
    }
