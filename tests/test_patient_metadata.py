"""
Unit Tests for Patient & Study Metadata Integrity.

Covers:
1. validate_patient_identifier function unit tests:
   - Rejection of file extensions (.jpg, .png, .dcm, .nii, etc.)
   - Rejection of raw uploaded filename matching
   - Rejection of auto-naming patterns (e.g. 'images (1)', 'scan_0001')
   - Defaulting empty / placeholder strings to 'UNKNOWN — NOT PROVIDED'
   - Acceptance of valid clinical patient IDs ('PT-98241', 'Jane Doe')
2. FastAPI endpoint integration (/api/v1/inference/upload & /api/v1/studies):
   - Missing patient_id sets 'UNKNOWN — NOT PROVIDED' and emits patient_warning
   - Filename as patient_id returns HTTP 422 with INVALID_PATIENT_IDENTIFIER
   - Valid patient_id passes and persists into report
"""

import io
import pytest
from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from medical_ai.preprocessing.patient_validator import validate_patient_identifier
from backend.app.main import app


def create_clean_slice_bytes() -> bytes:
    """Helper to generate a clean PNG scan bytes buffer for upload testing."""
    img = Image.new("L", (224, 224), color=5)
    draw = ImageDraw.Draw(img)
    draw.ellipse([30, 25, 194, 199], fill=110, outline=160, width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────────────────────
# 1. UNIT TESTS FOR validate_patient_identifier
# ─────────────────────────────────────────────────────────────────────────────


def test_valid_patient_identifiers_pass():
    """Valid clinical patient identifiers must pass cleanly."""
    valid_ids = ["PT-98241", "MRN-104920", "Jane Doe", "John Smith Jr.", "PATIENT_9410"]
    for pid in valid_ids:
        is_valid, clean_id, reason = validate_patient_identifier(pid, raw_filename="scan.png")
        assert is_valid is True, f"Expected '{pid}' to be valid, got reason: {reason}"
        assert clean_id == pid
        assert reason is None


def test_missing_and_empty_patient_id_defaults_to_unknown():
    """Empty or None patient IDs must safely default to 'UNKNOWN — NOT PROVIDED'."""
    placeholders = ["", "   ", None, "anonymous", "Anonymous Patient", "null", "none"]
    for ph in placeholders:
        is_valid, clean_id, reason = validate_patient_identifier(ph, raw_filename="scan.png")
        assert is_valid is True
        assert clean_id == "UNKNOWN — NOT PROVIDED"
        assert reason is None


def test_filename_with_extensions_as_patient_id_rejected():
    """Patient IDs containing image/scan file extensions must be rejected."""
    bad_ids = [
        "images (1).jpg",
        "scan_0001.png",
        "patient_brain.dcm",
        "brain_tumor.nii",
        "case104.tiff",
        "photo.jpeg",
    ]
    for bad in bad_ids:
        is_valid, clean_id, reason = validate_patient_identifier(bad, raw_filename="upload.png")
        assert is_valid is False, f"Expected '{bad}' to be rejected"
        assert "PATIENT_ID_CANNOT_BE_FILENAME" in reason


def test_matching_uploaded_filename_as_patient_id_rejected():
    """Patient IDs matching the raw uploaded filename must be rejected."""
    raw_name = "patient_scan_circles_removed.png"
    bad_inputs = ["patient_scan_circles_removed.png", "patient_scan_circles_removed"]

    for bad in bad_inputs:
        is_valid, clean_id, reason = validate_patient_identifier(bad, raw_filename=raw_name)
        assert is_valid is False
        assert ("PATIENT_ID_CANNOT_MATCH_FILENAME" in reason) or ("PATIENT_ID_CANNOT_BE_FILENAME" in reason)


def test_scanner_auto_naming_patterns_rejected():
    """Auto-generated camera/scanner names must be rejected."""
    auto_names = ["images (1)", "images (2)", "scan_0004", "img 123", "slice_09"]
    for name in auto_names:
        is_valid, clean_id, reason = validate_patient_identifier(name, raw_filename="any_file.png")
        assert is_valid is False
        assert "PATIENT_ID_CANNOT_BE_FILENAME" in reason


# ─────────────────────────────────────────────────────────────────────────────
# 2. FASTAPI ENDPOINT INTEGRATION TESTS
# ─────────────────────────────────────────────────────────────────────────────


def test_upload_endpoint_with_filename_as_patient_id_returns_422():
    """Sending a filename as patient_id or patient_name to /upload must return HTTP 422."""
    client = TestClient(app)
    scan_bytes = create_clean_slice_bytes()

    res = client.post(
        "/api/v1/inference/upload",
        files={"file": ("images (1).jpg", io.BytesIO(scan_bytes), "image/jpeg")},
        data={"patient_name": "images (1).jpg", "model_id": "resnet50"},
    )
    assert res.status_code == 422, f"Expected 422, got {res.status_code}"
    data = res.json()["detail"]
    assert data["error"] == "INVALID_PATIENT_IDENTIFIER"
    assert data["status"] == "REJECTED_INVALID_METADATA"


def test_upload_endpoint_without_patient_id_sets_unknown_with_warning():
    """Uploading without patient_id must default to UNKNOWN and include a clinical warning banner."""
    client = TestClient(app)
    scan_bytes = create_clean_slice_bytes()

    res = client.post(
        "/api/v1/inference/upload",
        files={"file": ("scan.png", io.BytesIO(scan_bytes), "image/png")},
        data={"model_id": "resnet50"},  # No patient_id provided
    )
    assert res.status_code == 200, f"Upload failed: {res.text}"
    json_data = res.json()
    assert json_data["patient_name"] == "UNKNOWN — NOT PROVIDED"
    assert json_data["patient_id"] == "UNKNOWN — NOT PROVIDED"
    assert json_data["patient_warning"] is not None
    assert "No patient identifier was provided" in json_data["patient_warning"]


def test_upload_endpoint_with_valid_patient_id_succeeds():
    """Uploading with a valid structured patient ID must preserve the patient identity."""
    client = TestClient(app)
    scan_bytes = create_clean_slice_bytes()

    res = client.post(
        "/api/v1/inference/upload",
        files={"file": ("raw_scan.png", io.BytesIO(scan_bytes), "image/png")},
        data={
            "patient_id": "PT-99412",
            "patient_name": "PT-99412",
            "age": "58",
            "sex": "F",
            "model_id": "resnet50",
        },
    )
    assert res.status_code == 200, f"Upload failed: {res.text}"
    json_data = res.json()
    assert json_data["patient_name"] == "PT-99412"
    assert json_data["patient_id"] == "PT-99412"
    assert json_data["patient_warning"] is None
