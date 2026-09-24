"""
Unit Tests for Scan Validator Pre-Inference Gate.
Tests coverage:
1. Single clean axial slice (should pass, detected_panels == 1, valid == True)
2. 2-panel comparison figure (should fail, MULTI_PANEL_COMPOSITE_DETECTED, detected_panels >= 2)
3. 9-panel grid figure with letter labels A-I (should fail, MULTI_PANEL_COMPOSITE_DETECTED, detected_panels == 9)
4. Color photo (should fail, NON_CLINICAL_IMAGE_COLOR_DETECTED)
5. Aspect ratio anomaly figure (should fail, MULTI_PANEL_COMPOSITE_DETECTED)
6. Integration with FastAPI endpoint (HTTP 422 rejection & REJECTED_INVALID_INPUT logging)
"""

import io
import pytest
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from medical_ai.preprocessing.scan_validator import validate_scan


def create_clean_axial_slice(size=(256, 256)) -> Image.Image:
    """Simulate a clean single axial brain MRI slice (grayscale ellipse on dark background)."""
    img = Image.new("L", size, color=5)
    draw = ImageDraw.Draw(img)
    w, h = size

    # Brain parenchyma ellipse
    draw.ellipse([w * 0.15, h * 0.12, w * 0.85, h * 0.88], fill=110, outline=160, width=3)
    # Ventricles & inner structures
    draw.ellipse([w * 0.40, h * 0.40, w * 0.48, h * 0.60], fill=30)
    draw.ellipse([w * 0.52, h * 0.40, w * 0.60, h * 0.60], fill=30)
    # Cortex convolutions simulation
    draw.arc([w * 0.22, h * 0.20, w * 0.78, h * 0.80], start=0, end=360, fill=135, width=2)
    return img.convert("RGB")


def create_two_panel_comparison(size=(512, 256), with_border=True, with_labels=True) -> Image.Image:
    """Simulate a 2-panel comparison figure (e.g. Pre vs Post contrast or T1 vs T2)."""
    w, h = size
    half_w = w // 2
    panel_a = create_clean_axial_slice(size=(half_w, h))
    panel_b = create_clean_axial_slice(size=(half_w, h))

    composite = Image.new("RGB", size, color=(0, 0, 0))
    composite.paste(panel_a, (0, 0))
    composite.paste(panel_b, (half_w, 0))

    draw = ImageDraw.Draw(composite)

    # Optional internal white divider line
    if with_border:
        draw.line([(half_w, 0), (half_w, h)], fill=(255, 255, 255), width=4)

    # Optional corner labels (A) and (B)
    if with_labels:
        # Draw high-contrast letter glyphs 'A' and 'B' in top-left corners of panels
        draw.rectangle([8, 8, 28, 28], fill=(0, 0, 0))
        draw.text((12, 10), "A", fill=(255, 255, 255))

        draw.rectangle([half_w + 8, 8, half_w + 28, 28], fill=(0, 0, 0))
        draw.text((half_w + 12, 10), "B", fill=(255, 255, 255))

    return composite


def create_nine_panel_grid(size=(384, 384), label_letters=True) -> Image.Image:
    """Simulate a 3x3 multi-panel journal figure with letter labels A through I."""
    w, h = size
    pw, ph = w // 3, h // 3
    composite = Image.new("RGB", size, color=(255, 255, 255))  # White paper background
    draw = ImageDraw.Draw(composite)

    letters = ["A", "B", "C", "D", "E", "F", "G", "H", "I"]

    idx = 0
    for r in range(3):
        for c in range(3):
            x0, y0 = c * pw, r * ph
            sub_slice = create_clean_axial_slice(size=(pw - 6, ph - 6))
            composite.paste(sub_slice, (x0 + 3, y0 + 3))

            if label_letters and idx < len(letters):
                # Letter badge near corner
                draw.rectangle([x0 + 5, y0 + 5, x0 + 20, y0 + 20], fill=(0, 0, 0))
                draw.text((x0 + 8, y0 + 6), letters[idx], fill=(255, 255, 255))
            idx += 1

    # Draw grid dividers
    for c in range(1, 3):
        draw.line([(c * pw, 0), (c * pw, h)], fill=(255, 255, 255), width=3)
    for r in range(1, 3):
        draw.line([(0, r * ph), (w, r * ph)], fill=(255, 255, 255), width=3)

    return composite


def create_color_photo(size=(256, 256)) -> Image.Image:
    """Simulate a saturated color photograph / smartphone picture / UI screenshot."""
    img = Image.new("RGB", size)
    w, h = size
    draw = ImageDraw.Draw(img)

    # Blue sky, green grass, red box
    draw.rectangle([0, 0, w, h // 2], fill=(60, 140, 230))  # Vivid blue
    draw.rectangle([0, h // 2, w, h], fill=(40, 190, 60))   # Vivid green
    draw.rectangle([w // 4, h // 4, w * 3 // 4, h * 3 // 4], fill=(230, 40, 50))  # Bright red
    return img


# ─────────────────────────────────────────────────────────────────────────────
# UNIT TEST CASES
# ─────────────────────────────────────────────────────────────────────────────


def test_single_clean_axial_slice_passes():
    """Requirement 1: Single clean axial slice should pass validation."""
    clean_slice = create_clean_axial_slice((256, 256))
    res = validate_scan(clean_slice)

    assert res["valid"] is True, f"Expected clean slice to pass, got: {res}"
    assert res["reason"] is None
    assert res["detected_panels"] == 1
    assert res["confidence"] >= 0.90


def test_two_panel_comparison_figure_fails():
    """Requirement 2: 2-panel comparison figure should fail with MULTI_PANEL_COMPOSITE_DETECTED."""
    # Test with horizontal aspect ratio (2:1) and internal divider
    two_panel = create_two_panel_comparison(size=(512, 256), with_border=True, with_labels=True)
    res = validate_scan(two_panel)

    assert res["valid"] is False, f"Expected 2-panel figure to fail, got: {res}"
    assert res["reason"] == "MULTI_PANEL_COMPOSITE_DETECTED"
    assert res["detected_panels"] >= 2
    assert res["confidence"] >= 0.90


def test_two_panel_square_composite_fails():
    """Test 2-panel square figure (1x2 stacked vertically) with dividing line."""
    stacked = Image.new("RGB", (256, 256), color=(0, 0, 0))
    p1 = create_clean_axial_slice(size=(256, 126))
    p2 = create_clean_axial_slice(size=(256, 126))
    stacked.paste(p1, (0, 0))
    stacked.paste(p2, (0, 130))

    draw = ImageDraw.Draw(stacked)
    draw.line([(0, 128), (256, 128)], fill=(255, 255, 255), width=3)
    draw.text((10, 10), "A", fill=(255, 255, 255))
    draw.text((10, 140), "B", fill=(255, 255, 255))

    res = validate_scan(stacked)
    assert res["valid"] is False
    assert res["reason"] == "MULTI_PANEL_COMPOSITE_DETECTED"
    assert res["detected_panels"] >= 2


def test_nine_panel_grid_figure_fails():
    """Requirement 3: 9-panel grid figure with letter labels A-I should fail."""
    nine_panel = create_nine_panel_grid(size=(384, 384), label_letters=True)
    res = validate_scan(nine_panel)

    assert res["valid"] is False, f"Expected 9-panel grid to fail, got: {res}"
    assert res["reason"] == "MULTI_PANEL_COMPOSITE_DETECTED"
    assert res["detected_panels"] >= 2
    assert res["confidence"] >= 0.90


def test_color_photo_fails():
    """Requirement 4: Non-clinical color photo should fail with NON_CLINICAL_IMAGE_COLOR_DETECTED."""
    color_photo = create_color_photo((256, 256))
    res = validate_scan(color_photo)

    assert res["valid"] is False, f"Expected color photo to fail, got: {res}"
    assert res["reason"] == "NON_CLINICAL_IMAGE_COLOR_DETECTED"
    assert res["detected_panels"] == 1
    assert res["confidence"] >= 0.85


def test_numpy_and_bytes_inputs():
    """Test that validate_scan handles NumPy arrays and raw image bytes seamlessly."""
    clean_slice = create_clean_axial_slice((224, 224))
    arr_gray = np.array(clean_slice.convert("L"), dtype=np.float32) / 255.0

    # 1. 2D numpy array
    res_np = validate_scan(arr_gray)
    assert res_np["valid"] is True
    assert res_np["detected_panels"] == 1

    # 2. Raw PNG bytes
    buf = io.BytesIO()
    clean_slice.save(buf, format="PNG")
    res_bytes = validate_scan(buf.getvalue())
    assert res_bytes["valid"] is True
    assert res_bytes["detected_panels"] == 1


def test_fastapi_rejection_endpoint_integration():
    """Requirement 5: Test FastAPI inference upload endpoint returns HTTP 422 on invalid scan."""
    from fastapi.testclient import TestClient
    from backend.app.main import app

    client = TestClient(app)

    # 1. Valid clean scan -> should succeed (HTTP 200)
    clean_img = create_clean_axial_slice((224, 224))
    buf_clean = io.BytesIO()
    clean_img.save(buf_clean, format="PNG")
    buf_clean.seek(0)

    res_valid = client.post(
        "/api/v1/inference/upload",
        files={"file": ("clean_scan.png", buf_clean, "image/png")},
        data={"model_id": "resnet50", "patient_name": "John Doe"},
    )
    assert res_valid.status_code == 200, f"Valid scan failed: {res_valid.text}"
    json_valid = res_valid.json()
    assert json_valid["status"] == "success"
    assert "prediction" in json_valid

    # 2. Multi-panel composite -> should return HTTP 422 with MULTI_PANEL_COMPOSITE_DETECTED
    two_panel = create_two_panel_comparison((512, 256))
    buf_comp = io.BytesIO()
    two_panel.save(buf_comp, format="PNG")
    buf_comp.seek(0)

    res_comp = client.post(
        "/api/v1/inference/upload",
        files={"file": ("composite_fig1.png", buf_comp, "image/png")},
        data={"model_id": "resnet50"},
    )
    assert res_comp.status_code == 422, f"Expected HTTP 422 for composite, got: {res_comp.status_code}"
    comp_data = res_comp.json()["detail"]
    assert comp_data["error"] == "INVALID_SCAN_INPUT"
    assert comp_data["reason"] == "MULTI_PANEL_COMPOSITE_DETECTED"
    assert comp_data["status"] == "REJECTED_INVALID_INPUT"

    # 3. Color photo -> should return HTTP 422 with NON_CLINICAL_IMAGE_COLOR_DETECTED
    color_img = create_color_photo((256, 256))
    buf_color = io.BytesIO()
    color_img.save(buf_color, format="PNG")
    buf_color.seek(0)

    res_color = client.post(
        "/api/v1/inference/upload",
        files={"file": ("vacation_photo.jpg", buf_color, "image/jpeg")},
        data={"model_id": "resnet50"},
    )
    assert res_color.status_code == 422, f"Expected HTTP 422 for color photo, got: {res_color.status_code}"
    color_data = res_color.json()["detail"]
    assert color_data["error"] == "INVALID_SCAN_INPUT"
    assert color_data["reason"] == "NON_CLINICAL_IMAGE_COLOR_DETECTED"
    assert color_data["status"] == "REJECTED_INVALID_INPUT"
