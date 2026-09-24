"""
Scan Validator Module for NeuroVision AI.
Pre-inference gate to detect and reject:
1. Multi-panel composite figures (e.g. journal figures with panels A, B, C, grids, or borders).
2. Non-clinical images (color photos, screenshots, high text density UI overlays).
3. Aspect ratio anomalies inconsistent with single radiological scans.
"""

from __future__ import annotations

import io
import re
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageStat


def _normalize_to_pil_and_array(
    image: Union[Image.Image, np.ndarray, bytes, io.BytesIO]
) -> Tuple[Image.Image, np.ndarray, np.ndarray]:
    """
    Convert any supported image input into:
    1. PIL RGB Image
    2. uint8 RGB numpy array (H, W, 3)
    3. float32 Grayscale numpy array (H, W) in range [0.0, 1.0]
    """
    if isinstance(image, bytes):
        pil_img = Image.open(io.BytesIO(image)).convert("RGB")
    elif isinstance(image, io.BytesIO):
        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image.copy()
        # Handle 4D or 3D volume batch inputs (take middle axial slice if 3D volume)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3:
            if arr.shape[0] in (1, 3) and arr.shape[0] < arr.shape[1]:  # (C, H, W)
                arr = np.transpose(arr, (1, 2, 0))
            if arr.shape[2] > 3:  # (H, W, D) 3D volume -> take middle slice
                mid_slice = arr.shape[2] // 2
                arr = arr[:, :, mid_slice]

        if arr.ndim == 2:  # Grayscale (H, W)
            if arr.max() <= 1.0 and arr.dtype in (np.float32, np.float64):
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            if arr.max() <= 1.0 and arr.dtype in (np.float32, np.float64):
                arr = (arr * 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            pil_img = Image.fromarray(arr).convert("RGB")
        else:
            raise ValueError(f"Unsupported image array dimensions: {arr.shape}")
    else:
        raise TypeError(f"Unsupported image input type: {type(image)}")

    rgb_np = np.array(pil_img, dtype=np.uint8)
    gray_np = np.mean(rgb_np.astype(np.float32) / 255.0, axis=2)
    return pil_img, rgb_np, gray_np


def _check_color_dominance(rgb_np: np.ndarray) -> Tuple[bool, float]:
    """
    Check if the image is non-grayscale (color photo, diagram, UI screenshot).
    Medical radiological scans (MRI, CT, X-Ray) are strictly near-grayscale.
    Returns: (is_color, saturation_metric)
    """
    r = rgb_np[:, :, 0].astype(np.float32)
    g = rgb_np[:, :, 1].astype(np.float32)
    b = rgb_np[:, :, 2].astype(np.float32)

    # Max channel difference per pixel
    diff = (np.abs(r - g) + np.abs(g - b) + np.abs(b - r)) / 3.0  # [0, 255]
    mean_diff = float(np.mean(diff))

    # HSV Saturation approximation: (max - min) / max
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        sat = np.where(max_c > 15, (max_c - min_c) / (max_c + 1e-6), 0.0)

    mean_sat = float(np.mean(sat))
    high_sat_ratio = float(np.mean(sat > 0.25))

    # Strict threshold for non-clinical color
    if mean_diff > 12.0 or mean_sat > 0.15 or high_sat_ratio > 0.12:
        return True, max(mean_sat, mean_diff / 255.0)

    return False, mean_sat


def _check_aspect_ratio(w: int, h: int) -> Tuple[bool, int, float]:
    """
    Check if aspect ratio is severely abnormal for a single radiological slice.
    Standard clinical slices are close to 1:1, 4:3, or 3:4 (0.65 to 1.55).
    Composites (2-panel horizontal/vertical) typically have ratios >= 1.75 or <= 0.58.
    Returns: (is_anomalous, estimated_panels, ratio)
    """
    ratio = float(w) / float(max(1, h))

    if ratio >= 1.70:
        panels = int(round(ratio))
        return True, max(2, panels), ratio
    elif ratio <= 0.58:
        panels = int(round(1.0 / ratio))
        return True, max(2, panels), ratio

    return False, 1, ratio


def _detect_gridlines_and_subpanels(gray_np: np.ndarray) -> Tuple[bool, int, float]:
    """
    Detect internal black/white dividing lines or borders splitting the image
    into regular rectangular sub-regions (e.g. 2x1, 1x2, 2x2, 3x3 grids).
    Returns: (is_composite, detected_panels, confidence)
    """
    h, w = gray_np.shape
    if h < 40 or w < 40:
        return False, 1, 0.0

    # Avoid outer 6% margin
    margin_y = max(2, int(h * 0.06))
    margin_x = max(2, int(w * 0.06))

    inner = gray_np[margin_y : h - margin_y, margin_x : w - margin_x]
    ih, iw = inner.shape

    # 1. Analyze row & column profiles
    row_means = np.mean(inner, axis=1)
    col_means = np.mean(inner, axis=0)
    row_vars = np.var(inner, axis=1)
    col_vars = np.var(inner, axis=0)

    # Valid internal separator row:
    # Must be in the central 20% - 80% range of the image
    # Must have non-trivial content both above and below it
    valid_h_splits = []
    for y in range(int(ih * 0.20), int(ih * 0.80)):
        is_white_row = (row_means[y] > 0.88) and (row_vars[y] < 0.02)
        is_black_row = (
            (row_means[y] < 0.03)
            and (row_vars[y] < 0.005)
            and (np.mean(inner[:y, :]) > 0.06)
            and (np.mean(inner[y:, :]) > 0.06)
            and (np.max(inner[max(0, y - 12) : y, :]) > 0.15)
            and (np.max(inner[y : min(ih, y + 12), :]) > 0.15)
        )
        if is_white_row or is_black_row:
            valid_h_splits.append(y)

    # Valid internal separator col:
    valid_v_splits = []
    for x in range(int(iw * 0.20), int(iw * 0.80)):
        is_white_col = (col_means[x] > 0.88) and (col_vars[x] < 0.02)
        is_black_col = (
            (col_means[x] < 0.03)
            and (col_vars[x] < 0.005)
            and (np.mean(inner[:, :x]) > 0.06)
            and (np.mean(inner[:, x:]) > 0.06)
            and (np.max(inner[:, max(0, x - 12) : x]) > 0.15)
            and (np.max(inner[:, x : min(iw, x + 12)]) > 0.15)
        )
        if is_white_col or is_black_col:
            valid_v_splits.append(x)

    def group_splits(indices: list[int], min_gap: int) -> list[int]:
        if not indices:
            return []
        clusters = []
        curr = [indices[0]]
        for idx in indices[1:]:
            if idx <= curr[-1] + 3:
                curr.append(idx)
            else:
                clusters.append(int(np.mean(curr)))
                curr = [idx]
        clusters.append(int(np.mean(curr)))
        filtered = []
        for c in clusters:
            if not filtered or (c - filtered[-1]) >= min_gap:
                filtered.append(c)
        return filtered

    h_clusters = group_splits(valid_h_splits, min_gap=int(ih * 0.18))
    v_clusters = group_splits(valid_v_splits, min_gap=int(iw * 0.18))

    if len(h_clusters) > 0 or len(v_clusters) > 0:
        total_panels = (len(h_clusters) + 1) * (len(v_clusters) + 1)
        if total_panels >= 2:
            return True, total_panels, 0.97

    # 2. Check for multi-quadrant structural centers of mass
    # (4 distinct anatomical subjects in 4 quadrants with boundary drop)
    quadrants = [
        gray_np[0 : h // 2, 0 : w // 2],
        gray_np[0 : h // 2, w // 2 : w],
        gray_np[h // 2 : h, 0 : w // 2],
        gray_np[h // 2 : h, w // 2 : w],
    ]

    has_content = [float(np.mean(q)) > 0.08 for q in quadrants]
    if all(has_content):
        # Check boundary sharpness at center cross
        center_h_val = float(np.mean(gray_np[h // 2 - 2 : h // 2 + 2, :]))
        center_v_val = float(np.mean(gray_np[:, w // 2 - 2 : w // 2 + 2]))
        # In a 2x2 composite, the center cross is either a dark valley or a white grid line
        if center_h_val < 0.04 or center_v_val < 0.04 or center_h_val > 0.85 or center_v_val > 0.85:
            return True, 4, 0.95

    return False, 1, 0.0


def _detect_ocr_panel_labels(pil_img: Image.Image, gray_np: np.ndarray) -> Tuple[bool, int, list[str]]:
    """
    Detect OCR-detectable panel labels (e.g. A, B, C, (a), (b), (c), I, II, III, A-I)
    near panel corners.
    """
    h, w = gray_np.shape

    # 1. Try pytesseract if available
    try:
        import pytesseract

        text = pytesseract.image_to_string(pil_img, config="--psm 11")
        found_tokens = re.findall(r"\b\([a-zA-Z0-9]\)\b|\b[A-I]\b|\b[a-i]\b|\b[I|V|X]+\b", text)
        distinct_tokens = list(set([t.strip("()").upper() for t in found_tokens if len(t.strip("()")) == 1]))
        if len(distinct_tokens) >= 2:
            return True, max(len(distinct_tokens), 2), distinct_tokens
    except Exception:
        pass

    # 2. Vision Heuristic for Corner Panel Badges in 2x2 or 3x3 grids
    # Look for high-contrast character badges positioned specifically in sub-panel corners
    detected_labels = []

    # Check 3x3 grid
    if h >= 120 and w >= 120:
        pw, ph = w // 3, h // 3
        badge_count_3x3 = 0
        for r in range(3):
            for c in range(3):
                x0, y0 = c * pw, r * ph
                corner = gray_np[y0 + 2 : y0 + int(ph * 0.28), x0 + 2 : x0 + int(pw * 0.28)]
                # Check for high contrast badge (both bright and dark pixels in corner)
                if np.max(corner) - np.min(corner) > 0.70:
                    bright = np.mean(corner > 0.85)
                    dark = np.mean(corner < 0.15)
                    if 0.03 <= bright <= 0.40 and 0.05 <= dark <= 0.60:
                        badge_count_3x3 += 1

        if badge_count_3x3 >= 3:
            return True, max(badge_count_3x3, 9), [f"Panel-{chr(65+i)}" for i in range(badge_count_3x3)]

    # Check 2x2 or 1x2 grid
    if h >= 80 and w >= 80:
        # Check 1x2 horizontal (2 panels side by side)
        c1 = gray_np[4 : int(h * 0.25), 4 : int(w * 0.20)]
        c2 = gray_np[4 : int(h * 0.25), w // 2 + 4 : w // 2 + int(w * 0.20)]
        
        c1_contrast = np.max(c1) - np.min(c1) > 0.70 and (0.02 <= np.mean(c1 > 0.85) <= 0.40)
        c2_contrast = np.max(c2) - np.min(c2) > 0.70 and (0.02 <= np.mean(c2 > 0.85) <= 0.40)

        if c1_contrast and c2_contrast:
            return True, 2, ["A", "B"]

    return False, 1, []



def _detect_excessive_text_overlays(gray_np: np.ndarray) -> Tuple[bool, float]:
    """
    Check if the image contains large blocks of extraneous UI text or document annotations
    inconsistent with standard DICOM pixel data.
    """
    h, w = gray_np.shape
    # Compute horizontal gradient density (text produces dense alternating vertical edges)
    diff_h = np.abs(gray_np[:, 1:] - gray_np[:, :-1])
    edge_density = float(np.mean(diff_h > 0.35))

    # Standard clean MRI/CT scans have low high-frequency edge density (< 0.04)
    # Heavy documents / screenshots with dense paragraphs have edge density > 0.08
    if edge_density > 0.085:
        return True, edge_density

    return False, edge_density


def validate_scan(image: Any) -> Dict[str, Any]:
    """
    Validate that an input image is a single, valid, clean clinical radiological scan.

    Returns:
    {
        "valid": bool,
        "reason": str | None,
        "confidence": float,
        "detected_panels": int
    }
    """
    try:
        pil_img, rgb_np, gray_np = _normalize_to_pil_and_array(image)
        h, w = gray_np.shape
    except Exception as exc:
        return {
            "valid": False,
            "reason": f"UNPARSEABLE_IMAGE_FORMAT: {str(exc)}",
            "confidence": 0.99,
            "detected_panels": 1,
        }

    # ── Check 1: Non-clinical color photo / diagram detection ──
    is_color, color_metric = _check_color_dominance(rgb_np)
    if is_color:
        return {
            "valid": False,
            "reason": "NON_CLINICAL_IMAGE_COLOR_DETECTED",
            "confidence": float(round(min(0.99, 0.85 + color_metric * 0.2), 2)),
            "detected_panels": 1,
        }

    # ── Check 2: Aspect ratio anomalies (multi-panel horizontal/vertical strips) ──
    is_bad_ar, ar_panels, ratio = _check_aspect_ratio(w, h)
    if is_bad_ar:
        return {
            "valid": False,
            "reason": "MULTI_PANEL_COMPOSITE_DETECTED",
            "confidence": float(round(min(0.99, 0.90 + abs(ratio - 1.0) * 0.05), 2)),
            "detected_panels": ar_panels,
        }

    # ── Check 3: Internal gridlines and rectangular sub-panel borders ──
    is_grid, grid_panels, grid_conf = _detect_gridlines_and_subpanels(gray_np)
    if is_grid:
        return {
            "valid": False,
            "reason": "MULTI_PANEL_COMPOSITE_DETECTED",
            "confidence": float(round(grid_conf, 2)),
            "detected_panels": grid_panels,
        }

    # ── Check 4: OCR / corner panel labels (A, B, C, (a), (b), I, II, III, A-I) ──
    has_labels, label_panels, detected_labels = _detect_ocr_panel_labels(pil_img, gray_np)
    if has_labels:
        return {
            "valid": False,
            "reason": "MULTI_PANEL_COMPOSITE_DETECTED",
            "confidence": 0.98,
            "detected_panels": label_panels,
        }

    # ── Check 5: Excessive non-anatomical text density / UI overlay ──
    is_heavy_text, text_density = _detect_excessive_text_overlays(gray_np)
    if is_heavy_text:
        return {
            "valid": False,
            "reason": "EXCESSIVE_TEXT_OVERLAY_DETECTED",
            "confidence": 0.91,
            "detected_panels": 1,
        }

    # ── Single Valid Clinical Scan ──
    return {
        "valid": True,
        "reason": None,
        "confidence": 0.98,
        "detected_panels": 1,
    }
