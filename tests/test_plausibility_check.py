"""
Unit Tests for Post-Inference Plausibility Validator & Safe Abstention Engine.

Covers:
1. Normal valid finding (passes -> REPORTABLE, passed == True)
2. 431mm diameter finding (fails -> ANATOMICALLY_IMPOSSIBLE_DIAMETER)
3. 1.0 dB SNR finding (fails -> INCONCLUSIVE_LOW_QUALITY)
4. High-confidence finding (>75%) paired with a failing check (triggers SAFE_ABSTENTION_TRIGGERED)
5. Lesion volume > 1500 cm³ (fails -> ANATOMICALLY_IMPOSSIBLE_VOLUME)
6. Lesion coverage > 90% (fails -> EXCESSIVE_COVERAGE_ARTIFACT)
7. Contrast < 10% (flags -> LOW_CONTRAST_REVIEW_REQUIRED)
"""

import pytest
from medical_ai.postprocessing.plausibility_check import check_plausibility


def test_normal_valid_finding_passes():
    """Requirement: Normal clinically realistic finding should pass validation."""
    valid_finding = {
        "prediction": "Glioma (High-Grade Suspect)",
        "confidence": 0.88,
        "lesion_volume_cm3": 18.5,
        "max_diameter_mm": 32.0,
        "lesion_coverage_percent": 8.5,
        "snr": 18.4,
        "contrast_index": 42.0,
    }

    result = check_plausibility(valid_finding)

    assert result["passed"] is True
    assert result["final_status"] == "REPORTABLE"
    assert result["is_reportable"] is True
    assert result["override_applied"] is False
    assert result["confidence_display"] is None
    assert len(result["flags"]) == 0


def test_anatomically_impossible_diameter_fails():
    """Requirement: 431mm diameter on human brain should fail (max anatomical threshold is 250mm)."""
    impossible_diameter_finding = {
        "prediction": "Glioma",
        "confidence": 0.60,  # Low confidence, does not trigger safe abstention override
        "lesion_volume_cm3": 25.0,
        "max_diameter_mm": 431.0,  # Physically impossible (> 250mm)
        "lesion_coverage_percent": 15.0,
        "snr": 15.0,
        "contrast_index": 35.0,
    }

    result = check_plausibility(impossible_diameter_finding)

    assert result["passed"] is False
    assert "ANATOMICALLY_IMPOSSIBLE_DIAMETER" in result["flags"]
    assert result["final_status"] == "ANATOMICALLY_IMPOSSIBLE"
    assert result["is_reportable"] is False


def test_low_snr_forces_inconclusive():
    """Requirement: Degraded scan with SNR < 5.0 dB forces status to INCONCLUSIVE_LOW_QUALITY."""
    low_snr_finding = {
        "prediction": "Normal Brain",
        "confidence": 0.55,  # Moderate confidence
        "lesion_volume_cm3": 0.0,
        "max_diameter_mm": 0.0,
        "lesion_coverage_percent": 0.0,
        "snr": 1.0,  # Severely degraded (< 5.0 dB)
        "contrast_index": 20.0,
    }

    result = check_plausibility(low_snr_finding)

    assert result["passed"] is False
    assert "LOW_SNR" in result["flags"]
    assert result["final_status"] == "INCONCLUSIVE_LOW_QUALITY"
    assert result["is_reportable"] is False


def test_high_confidence_with_failing_check_triggers_safe_abstention():
    """Requirement: High confidence (>75%) on failing data must trigger SAFE_ABSTENTION_TRIGGERED."""
    # Scenario A: High confidence (81%+) with 431mm diameter
    high_conf_bad_diameter = {
        "prediction": "Glioma",
        "confidence": 0.81,  # 81% confident
        "lesion_volume_cm3": 30.0,
        "max_diameter_mm": 431.0,  # Impossible diameter
        "snr": 14.0,
        "contrast_index": 30.0,
    }

    result_a = check_plausibility(high_conf_bad_diameter)

    assert result_a["passed"] is False
    assert result_a["final_status"] == "SAFE_ABSTENTION_TRIGGERED"
    assert result_a["override_applied"] is True
    assert result_a["confidence_display"] == "Not Reportable — Manual Review Required"
    assert "ANATOMICALLY_IMPOSSIBLE_DIAMETER" in result_a["flags"]
    assert "SAFE_ABSTENTION_TRIGGERED" in result_a["flags"]

    # Scenario B: High confidence (92%) on 1.0 dB SNR scan
    high_conf_bad_snr = {
        "prediction": "Meningioma",
        "confidence": 0.92,  # 92% confident
        "lesion_volume_cm3": 12.0,
        "max_diameter_mm": 24.0,
        "snr": 1.0,  # 1.0 dB SNR
        "contrast_index": 25.0,
    }

    result_b = check_plausibility(high_conf_bad_snr)

    assert result_b["passed"] is False
    assert result_b["final_status"] == "SAFE_ABSTENTION_TRIGGERED"
    assert result_b["override_applied"] is True
    assert result_b["confidence_display"] == "Not Reportable — Manual Review Required"
    assert "LOW_SNR" in result_b["flags"]


def test_excessive_lesion_volume_fails():
    """Test that lesion volume exceeding cranial capacity (1500 cm³) fails."""
    huge_volume_finding = {
        "prediction": "Glioma",
        "confidence": 0.50,
        "lesion_volume_cm3": 1850.0,  # Exceeds cranial cavity volume
        "max_diameter_mm": 120.0,
        "snr": 12.0,
        "contrast_index": 30.0,
    }

    result = check_plausibility(huge_volume_finding)
    assert result["passed"] is False
    assert "ANATOMICALLY_IMPOSSIBLE_VOLUME" in result["flags"]
    assert result["final_status"] == "ANATOMICALLY_IMPOSSIBLE"


def test_excessive_coverage_artifact_fails():
    """Test that near-total coverage (> 90%) fails as segmentation artifact."""
    artifact_finding = {
        "prediction": "Glioma",
        "confidence": 0.70,
        "lesion_volume_cm3": 40.0,
        "max_diameter_mm": 50.0,
        "lesion_coverage_percent": 94.5,  # > 90%
        "snr": 12.0,
        "contrast_index": 30.0,
    }

    result = check_plausibility(artifact_finding)
    assert result["passed"] is False
    assert "EXCESSIVE_COVERAGE_ARTIFACT" in result["flags"]


def test_low_contrast_flags_warning():
    """Test that contrast < 10% adds LOW_CONTRAST_REVIEW_REQUIRED flag."""
    low_contrast_finding = {
        "prediction": "Normal",
        "confidence": 0.65,
        "lesion_volume_cm3": 0.0,
        "max_diameter_mm": 0.0,
        "snr": 14.0,
        "contrast_index": 6.5,  # < 10%
    }

    result = check_plausibility(low_contrast_finding)
    assert "LOW_CONTRAST_REVIEW_REQUIRED" in result["flags"]
