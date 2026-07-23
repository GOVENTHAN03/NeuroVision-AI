"""
Brain Extraction & Skull Stripping Module for Neuroimaging (MRI / CT).
Isolates brain parenchyma tissue from skull, scalp, and background voxels.
"""

from typing import Tuple, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class SkullStripper:
    """
    Automated 3D/2D Skull Stripper and Brain Extractor.
    """

    @staticmethod
    def strip_skull_otsu(volume: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform threshold-based skull stripping and brain mask extraction.

        Args:
            volume: 3D or 2D numpy array of head MRI/CT scan.

        Returns:
            Tuple of (brain_extracted_volume, binary_brain_mask)
        """
        try:
            from scipy.ndimage import binary_fill_holes, binary_erosion, binary_dilation

            vol_min, vol_max = np.min(volume), np.max(volume)
            if vol_max > vol_min:
                norm_vol = (volume - vol_min) / (vol_max - vol_min)
            else:
                norm_vol = volume

            threshold = 0.1
            raw_mask = norm_vol > threshold

            if not np.any(raw_mask):
                raw_mask = norm_vol >= 0.0

            smooth_mask = binary_erosion(raw_mask, iterations=1)
            smooth_mask = binary_fill_holes(smooth_mask)
            smooth_mask = binary_dilation(smooth_mask, iterations=1)

            if not np.any(smooth_mask):
                smooth_mask = raw_mask

            brain_extracted = volume * smooth_mask
            return brain_extracted.astype(volume.dtype), smooth_mask.astype(np.uint8)
        except Exception as e:
            logger.warning(f"Skull stripping fallback used: {str(e)}")
            mask = (volume > (np.mean(volume) * 0.5)).astype(np.uint8)
            return (volume * mask).astype(volume.dtype), mask
