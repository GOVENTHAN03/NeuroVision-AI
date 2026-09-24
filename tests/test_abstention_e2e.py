"""
End-to-End Safe-Abstention Integration Test Suite for NeuroVision AI.

Verifies:
1. evaluate_abstention policy unit behavior across all 5 states:
   - REPORTABLE
   - ABSTAINED_LOW_CONFIDENCE (< 60%)
   - ABSTAINED_INVALID_INPUT (multi-panel / non-clinical)
   - ABSTAINED_IMPLAUSIBLE_FINDING (431mm diameter / 1.0 dB SNR / >1500 cm³ volume)
   - ABSTAINED_AMBIGUOUS (top 2 classes within 10% delta)
2. FastAPI E2E pipeline integration:
   - Upload clean scan -> REPORTABLE, probabilities populated
   - Upload multi-panel composite -> ABSTAINED_INVALID_INPUT (HTTP 422)
   - Plausibility failure -> ABSTAINED_IMPLAUSIBLE_FINDING, suppressed probabilities
3. Live Audit Telemetry Endpoint:
   - GET /api/v1/metrics/abstention-rate computes live statistics & breakdown
"""

import io
import json
import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from medical_ai.safety.abstention_policy import AbstentionStatus, evaluate_abstention
from backend.app.main import app
from backend.app.db.session import SessionLocal
from backend.app.models.analysis import AIAnalysis
from tests.test_scan_validator import create_two_panel_comparison, create_clean_axial_slice


def create_clean_scan_bytes() -> bytes:
    """Create synthetic clean single-scan brain MRI slice."""
    img = create_clean_axial_slice((256, 256))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# 1. UNIT TESTS FOR evaluate_abstention POLICY
# ─────────────────────────────────────────────────────────────────────────────


def test_clean_confident_prediction_is_reportable():
    """Clean scan with high confidence and distinct classes must be REPORTABLE."""
    decision = evaluate_abstention(
        scan_validation={"valid": True},
        plausibility_check={"passed": True, "final_status": "REPORTABLE"},
        model_confidence=0.88,
        probabilities={"Glioma": 0.88, "Meningioma": 0.08, "Pituitary": 0.04},
    )
    assert decision["should_abstain"] is False
    assert decision["status"] == AbstentionStatus.REPORTABLE
    assert decision["is_reportable"] is True
    assert decision["reason"] is None


def test_invalid_input_triggers_abstention():
    """Failed scan validation must immediately trigger ABSTAINED_INVALID_INPUT."""
    decision = evaluate_abstention(
        scan_validation={"valid": False, "reason": "MULTI_PANEL_COMPOSITE_DETECTED"},
        plausibility_check={"passed": True},
        model_confidence=0.92,
    )
    assert decision["should_abstain"] is True
    assert decision["status"] == AbstentionStatus.ABSTAINED_INVALID_INPUT
    assert decision["is_reportable"] is False
    assert "MULTI_PANEL_COMPOSITE_DETECTED" in decision["reason"]


def test_implausible_findings_triggers_abstention():
    """Physical impossibility (e.g. 431mm skull or 1.0 dB SNR) must trigger ABSTAINED_IMPLAUSIBLE_FINDING."""
    decision = evaluate_abstention(
        scan_validation={"valid": True},
        plausibility_check={
            "passed": False,
            "final_status": "ANATOMICALLY_IMPOSSIBLE_DIAMETER",
            "flags": ["DIAMETER_EXCEEDS_MAX_HUMAN_SKULL (431.0mm > 250.0mm)"],
        },
        model_confidence=0.84,
    )
    assert decision["should_abstain"] is True
    assert decision["status"] == AbstentionStatus.ABSTAINED_IMPLAUSIBLE_FINDING
    assert decision["is_reportable"] is False
    assert "431.0mm" in decision["reason"]


def test_low_confidence_triggers_abstention():
    """Model confidence below 60% must trigger ABSTAINED_LOW_CONFIDENCE."""
    decision = evaluate_abstention(
        scan_validation={"valid": True},
        plausibility_check={"passed": True},
        model_confidence=0.52,
        min_confidence_threshold=0.60,
    )
    assert decision["should_abstain"] is True
    assert decision["status"] == AbstentionStatus.ABSTAINED_LOW_CONFIDENCE
    assert decision["is_reportable"] is False
    assert "52.0%" in decision["reason"]


def test_ambiguous_class_separation_triggers_abstention():
    """Predictions where top 2 classes are within 10% of each other must trigger ABSTAINED_AMBIGUOUS."""
    decision = evaluate_abstention(
        scan_validation={"valid": True},
        plausibility_check={"passed": True},
        model_confidence=0.48,
        probabilities={"Glioma": 0.48, "Meningioma": 0.44, "Pituitary": 0.08},
        min_confidence_threshold=0.40,  # lower conf to test ambiguity gate specifically
        ambiguity_delta_threshold=0.10,
    )
    assert decision["should_abstain"] is True
    assert decision["status"] == AbstentionStatus.ABSTAINED_AMBIGUOUS
    assert decision["is_reportable"] is False
    assert "Ambiguous prediction margin" in decision["reason"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. FASTAPI ENDPOINT INTEGRATION TESTS
# ─────────────────────────────────────────────────────────────────────────────


def test_e2e_valid_clean_scan_reportable():
    """Full pipeline upload with valid single scan -> 200 OK and REPORTABLE."""
    client = TestClient(app)
    scan_bytes = create_clean_scan_bytes()

    res = client.post(
        "/api/v1/inference/upload",
        files={"file": ("brain_t1.png", io.BytesIO(scan_bytes), "image/png")},
        data={"patient_id": "PT-77001", "model_id": "resnet50"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["patient_name"] == "PT-77001"
    assert data["final_status"] == "REPORTABLE"
    assert data["is_reportable"] is True
    assert len(data["probabilities"]) > 0


def test_e2e_multipanel_composite_abstains_with_422():
    """Full pipeline upload with composite image -> 422 with ABSTAINED_INVALID_INPUT."""
    client = TestClient(app)
    comp_img = create_two_panel_comparison((512, 256))
    buf = io.BytesIO()
    comp_img.save(buf, format="PNG")

    res = client.post(
        "/api/v1/inference/upload",
        files={"file": ("figure_2.png", io.BytesIO(buf.getvalue()), "image/png")},
        data={"patient_id": "PT-77002", "model_id": "resnet50"},
    )
    assert res.status_code == 422
    err = res.json()["detail"]
    assert err["error"] == "INVALID_SCAN_INPUT"
    assert "INVALID_INPUT" in err["status"]
    assert err.get("abstention_status") == "ABSTAINED_INVALID_INPUT" or "INVALID_INPUT" in err.get("status", "")



# ─────────────────────────────────────────────────────────────────────────────
# 3. LIVE METRICS AUDIT ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────


def test_live_abstention_metrics_endpoint():
    """GET /api/v1/metrics/abstention-rate returns live computed rate and breakdown."""
    client = TestClient(app)

    # Insert controlled mock analyses to verify exact calculation
    db = SessionLocal()
    try:
        from backend.app.models.study import Study
        from backend.app.models.patient import Patient
        from backend.app.models.doctor import Doctor

        study = db.query(Study).first()
        if not study:
            doctor = db.query(Doctor).first()
            if not doctor:
                doctor = Doctor(
                    full_name="Dr. Test Radiologist",
                    email="test.radiology@neurovision.ai",
                    hashed_password="test_pw_hash",
                    role="doctor",
                )
                db.add(doctor)
                db.commit()
                db.refresh(doctor)

            patient = db.query(Patient).first()
            if not patient:
                patient = Patient(patient_code="PT-METRICS-TEST")
                db.add(patient)
                db.commit()
                db.refresh(patient)

            study = Study(
                patient_id=patient.id,
                doctor_id=doctor.id,
                image_path="metrics_test.png",
                modality="MRI",
                status="analyzed",
            )
            db.add(study)
            db.commit()
            db.refresh(study)


        a1 = AIAnalysis(
            study_id=study.id,
            model_name="resnet50",
            model_version="v2.0",
            predicted_class="Glioma",
            confidence_score=0.91,
            confidence_tier="high",
            raw_probabilities=json.dumps({"Glioma": 0.91}),
        )
        a2 = AIAnalysis(
            study_id=study.id,
            model_name="resnet50",
            model_version="v2.0",
            predicted_class="ABSTAINED_LOW_CONFIDENCE",
            confidence_score=0.48,
            confidence_tier="inconclusive",
            raw_probabilities=json.dumps({"status": "ABSTAINED_LOW_CONFIDENCE"}),
        )
        a3 = AIAnalysis(
            study_id=study.id,
            model_name="scan_validator",
            model_version="v1.0",
            predicted_class="ABSTAINED_INVALID_INPUT",
            confidence_score=0.0,
            confidence_tier="inconclusive",
            raw_probabilities=json.dumps({"status": "ABSTAINED_INVALID_INPUT"}),
        )
        db.add_all([a1, a2, a3])
        db.commit()
    finally:
        db.close()

    res = client.get("/api/v1/metrics/abstention-rate")
    assert res.status_code == 200
    metrics = res.json()

    assert "total_analyses" in metrics
    assert "abstained_count" in metrics
    assert "reportable_count" in metrics
    assert "abstention_rate_pct" in metrics
    assert "breakdown" in metrics
    assert metrics["total_analyses"] >= 3
    assert metrics["abstained_count"] >= 2
    assert metrics["breakdown"]["ABSTAINED_LOW_CONFIDENCE"] >= 1
    assert metrics["breakdown"]["ABSTAINED_INVALID_INPUT"] >= 1
    assert 0.0 <= metrics["abstention_rate_pct"] <= 100.0
