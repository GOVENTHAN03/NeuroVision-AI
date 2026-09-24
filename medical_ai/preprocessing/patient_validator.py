"""
Patient and Study Metadata Integrity Validator for NeuroVision AI.

Ensures:
1. Patient identifiers are never inferred or populated from raw image filenames.
2. Filename patterns (e.g. extensions like .jpg, .png, .dcm, or default scanner strings like 'images (1)')
   are rejected with HTTP 422.
3. Missing patient identifiers are explicitly standardized to 'UNKNOWN — NOT PROVIDED'.
4. Warning banners are triggered for unlinked patient records.
"""

from __future__ import annotations

import re
from typing import Optional, Tuple

FILENAME_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".dcm",
    ".dicom",
    ".nii",
    ".nii.gz",
    ".tiff",
    ".tif",
    ".webp",
    ".bmp",
    ".svs",
)

DISALLOWED_DEFAULT_NAMES = (
    "anonymous",
    "anonymous patient",
    "none",
    "null",
    "undefined",
    "sample",
    "test",
    "temp",
    "image",
    "images",
    "scan",
    "scans",
)


def validate_patient_identifier(
    patient_id: Optional[str], raw_filename: Optional[str] = None
) -> Tuple[bool, str, Optional[str]]:
    """
    Validate a patient identifier.

    Returns:
    (is_valid: bool, sanitized_id: str, error_reason: str | None)

    Rules:
    - If empty, whitespace-only, or generic placeholder: returns (True, "UNKNOWN — NOT PROVIDED", None).
    - If contains file extensions (e.g. '.jpg', '.png'): returns (False, "UNKNOWN — NOT PROVIDED", "PATIENT_ID_CANNOT_BE_FILENAME").
    - If matches the raw uploaded filename (with or without extension): returns (False, "UNKNOWN — NOT PROVIDED", "PATIENT_ID_CANNOT_MATCH_FILENAME").
    - If matches camera/scanner default patterns (e.g. 'images (1)', 'scan_0001'): returns (False, "UNKNOWN — NOT PROVIDED", "PATIENT_ID_CANNOT_BE_FILENAME_PATTERN").
    - Otherwise returns (True, cleaned_patient_id, None).
    """
    if not patient_id or not patient_id.strip():
        return True, "UNKNOWN — NOT PROVIDED", None

    clean_id = patient_id.strip()
    lower_id = clean_id.lower()

    if lower_id in DISALLOWED_DEFAULT_NAMES:
        return True, "UNKNOWN — NOT PROVIDED", None

    # 1. Reject if clean_id contains a common image file extension
    for ext in FILENAME_EXTENSIONS:
        if lower_id.endswith(ext) or ext in lower_id:
            return (
                False,
                "UNKNOWN — NOT PROVIDED",
                f"PATIENT_ID_CANNOT_BE_FILENAME: Patient ID '{clean_id}' contains file extension '{ext}'",
            )

    # 2. Reject if clean_id matches the raw uploaded filename
    if raw_filename and raw_filename.strip():
        raw_name = raw_filename.strip().lower()
        raw_base = raw_name.rsplit(".", 1)[0] if "." in raw_name else raw_name
        if lower_id == raw_name or lower_id == raw_base:
            return (
                False,
                "UNKNOWN — NOT PROVIDED",
                f"PATIENT_ID_CANNOT_MATCH_FILENAME: Patient ID '{clean_id}' matches uploaded file name '{raw_filename}'",
            )

    # 3. Reject if clean_id matches typical scanner/camera auto-generated filenames
    # e.g. "images (1)", "scan_0001", "img-20230818", "figure 3", "slice_04"
    if re.match(
        r"^(image|images|scan|scans|img|imgs|photo|photos|pic|pics|figure|fig|slice|slices)[\s_\-\(\)\d]+$",
        lower_id,
    ):
        return (
            False,
            "UNKNOWN — NOT PROVIDED",
            f"PATIENT_ID_CANNOT_BE_FILENAME_PATTERN: Patient ID '{clean_id}' matches auto-generated file naming pattern",
        )

    return True, clean_id, None
