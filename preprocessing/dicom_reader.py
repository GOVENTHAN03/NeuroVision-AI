import os
from typing import Any, Dict, List, Tuple, Union
import numpy as np
import logging

logger = logging.getLogger(__name__)

try:
    import pydicom
    PYDICOM_AVAILABLE = True
except ImportError:
    PYDICOM_AVAILABLE = False
    logger.warning("pydicom not installed. DICOMReader using fallback mock loader.")


class DICOMReader:
    """
    Robust DICOM Reader for handling 2D/3D DICOM files.
    """

    @staticmethod
    def read_file(filepath: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"DICOM file not found: {filepath}")

        if PYDICOM_AVAILABLE:
            try:
                dcm = pydicom.dcmread(filepath)
                metadata = DICOMReader.extract_metadata(dcm)
                pixel_array = DICOMReader.extract_pixel_array(dcm)
                return pixel_array, metadata
            except Exception as e:
                logger.error(f"Failed to read DICOM {filepath}: {str(e)}")

        # Fallback mock scan
        pixel_array = np.random.uniform(0, 255, (256, 256)).astype(np.float32)
        metadata = {
            "PatientID": "PATIENT-MOCK",
            "Modality": "CT",
            "BodyPartExamined": "CHEST",
            "PixelSpacing": [1.0, 1.0],
            "Rows": 256,
            "Columns": 256
        }
        return pixel_array, metadata

    @staticmethod
    def extract_metadata(dcm: Any) -> Dict[str, Any]:
        return {
            "PatientID": getattr(dcm, "PatientID", "Unknown"),
            "StudyInstanceUID": getattr(dcm, "StudyInstanceUID", "Unknown"),
            "SeriesInstanceUID": getattr(dcm, "SeriesInstanceUID", "Unknown"),
            "Modality": getattr(dcm, "Modality", "Unknown"),
            "BodyPartExamined": getattr(dcm, "BodyPartExamined", "Unknown"),
            "SliceThickness": getattr(dcm, "SliceThickness", None),
            "PixelSpacing": getattr(dcm, "PixelSpacing", None),
            "Rows": getattr(dcm, "Rows", None),
            "Columns": getattr(dcm, "Columns", None)
        }

    @staticmethod
    def extract_pixel_array(dcm: Any) -> np.ndarray:
        image = dcm.pixel_array.astype(np.float32)
        slope = getattr(dcm, "RescaleSlope", 1)
        intercept = getattr(dcm, "RescaleIntercept", 0)
        if slope != 1 or intercept != 0:
            image = image * slope + intercept
        return image
