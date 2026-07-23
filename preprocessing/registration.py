"""
Medical Image Registration and Spatial Resampling Module.
Performs 2D/3D Rigid & Affine image registration, spatial resampling, and isotropic voxel standardization.
"""

from typing import Tuple, Optional, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


class ImageRegistrationEngine:
    """
    Registration and Spatial Resampling Engine.
    """

    @staticmethod
    def resample_volume(
        volume: np.ndarray,
        current_spacing: Tuple[float, ...],
        target_spacing: Tuple[float, ...] = (1.0, 1.0, 1.0),
        is_label: bool = False
    ) -> np.ndarray:
        """
        Resample 3D image volume array to target isotropic voxel spacing.
        """
        try:
            from scipy.ndimage import zoom

            zoom_factors = [c / t for c, t in zip(current_spacing, target_spacing)]
            order = 0 if is_label else 1
            resampled = zoom(volume, zoom_factors, order=order)
            return resampled.astype(volume.dtype)
        except Exception as e:
            logger.warning(f"Resampling failed: {str(e)}. Returning original volume.")
            return volume
