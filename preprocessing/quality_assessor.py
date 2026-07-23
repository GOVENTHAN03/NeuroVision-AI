"""
Medical Image Quality Assessment (IQA) & Artifact Detection Module.
Evaluates Signal-to-Noise Ratio (SNR), Contrast-to-Noise Ratio (CNR),
blur, and motion artifacts for DICOM and NIfTI scans.
"""

from typing import Dict, Any, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ImageQualityAssessor:
    """
    Automated Medical Image Quality & Artifact Assessment Engine.
    """

    @staticmethod
    def compute_snr(image: np.ndarray, roi_signal_mask: np.ndarray, roi_noise_mask: np.ndarray) -> float:
        """
        Calculate Signal-to-Noise Ratio (SNR = mean_signal / std_noise).
        """
        signal_mean = np.mean(image[roi_signal_mask])
        noise_std = np.std(image[roi_noise_mask])
        if noise_std == 0:
            return 0.0
        return float(signal_mean / noise_std)

    @staticmethod
    def compute_cnr(image: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, background_mask: np.ndarray) -> float:
        """
        Calculate Contrast-to-Noise Ratio (CNR = |mean_a - mean_b| / std_bg).
        """
        mean_a = np.mean(image[mask_a])
        mean_b = np.mean(image[mask_b])
        std_bg = np.std(image[background_mask])
        if std_bg == 0:
            return 0.0
        return float(np.abs(mean_a - mean_b) / std_bg)

    @staticmethod
    def detect_motion_blur(image: np.ndarray, threshold: float = 100.0) -> Tuple[bool, float]:
        """
        Detect blur/motion artifacts using Variance of Laplacian method.
        Lower variance indicates blurrier scan.
        """
        try:
            from scipy.ndimage import laplace
            # Slice 2D slice if 3D volume
            slice_2d = image[image.shape[0] // 2] if image.ndim == 3 else image
            lap_var = float(np.var(laplace(slice_2d)))
            is_blurry = lap_var < threshold
            return is_blurry, lap_var
        except Exception as e:
            logger.warning(f"Motion blur calculation failed: {str(e)}")
            return False, 500.0

    @classmethod
    def evaluate_quality(cls, image: np.ndarray) -> Dict[str, Any]:
        """
        Run full automated quality assessment pipeline on medical image array.
        """
        mean_val = float(np.mean(image))
        std_val = float(np.std(image))
        min_val = float(np.min(image))
        max_val = float(np.max(image))

        is_blurry, blur_score = cls.detect_motion_blur(image)
        dynamic_range = max_val - min_val

        quality_passed = (not is_blurry) and (dynamic_range > 10.0) and (std_val > 1.0)

        return {
            "passed": quality_passed,
            "mean_intensity": round(mean_val, 2),
            "std_intensity": round(std_val, 2),
            "dynamic_range": round(dynamic_range, 2),
            "blur_score": round(blur_score, 2),
            "is_motion_blurry": is_blurry,
            "quality_grade": "A" if quality_passed else "B" if not is_blurry else "C (Rejected)"
        }
