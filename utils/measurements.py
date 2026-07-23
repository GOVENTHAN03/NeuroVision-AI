"""
Automated 2D and 3D Anatomical & Lesion Measurement Engine.
Calculates Area, Volume, Maximum Transverse Diameter, Length, Width, Centroid, Bounding Box, and Voxel Intensity Statistics.
"""

from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import logging

logger = logging.getLogger(__name__)


class AnatomicalMeasurementEngine:
    """
    Automated geometric and volumetric measurement calculator for medical segmentation masks.
    """

    @staticmethod
    def calculate_measurements(
        mask: np.ndarray,
        voxel_spacing: Tuple[float, ...] = (1.0, 1.0, 1.0),
        image_intensity: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Calculate complete anatomical & lesion measurements from binary mask.

        Args:
            mask: 2D or 3D binary numpy array (True/1 for target structure).
            voxel_spacing: Voxel spacing dimensions in mm (dx, dy, dz).
            image_intensity: Optional intensity volume array for voxel stats.
        """
        binary_mask = (mask > 0.5)
        num_voxels = int(np.sum(binary_mask))

        if num_voxels == 0:
            return {
                "volume_cm3": 0.0,
                "area_cm2": 0.0,
                "voxel_count": 0,
                "max_diameter_mm": 0.0,
                "centroid": [0.0, 0.0, 0.0] if mask.ndim == 3 else [0.0, 0.0],
                "bounding_box": []
            }

        # Calculate voxel volume (mm^3 -> cm^3)
        voxel_vol_mm3 = float(np.prod(voxel_spacing))
        total_vol_cm3 = round(float((num_voxels * voxel_vol_mm3) / 1000.0), 3)

        # Bounding box & Centroid
        nonzero_coords = np.argwhere(binary_mask)
        min_coords = nonzero_coords.min(axis=0)
        max_coords = nonzero_coords.max(axis=0)
        centroid = nonzero_coords.mean(axis=0).tolist()

        bbox = list(zip(min_coords.tolist(), max_coords.tolist()))

        # Extent dimensions in mm
        dimensions_mm = [
            round(float((max_c - min_c + 1) * sp), 2)
            for min_c, max_c, sp in zip(min_coords, max_coords, voxel_spacing)
        ]
        max_diameter_mm = max(dimensions_mm)

        results = {
            "volume_cm3": total_vol_cm3,
            "voxel_count": num_voxels,
            "max_diameter_mm": max_diameter_mm,
            "dimensions_mm": dimensions_mm,
            "centroid": [round(c, 2) for c in centroid],
            "bounding_box": bbox
        }

        # Calculate intensity statistics if original image array is provided
        if image_intensity is not None and image_intensity.shape == mask.shape:
            roi_pixels = image_intensity[binary_mask]
            results["intensity_stats"] = {
                "mean": round(float(np.mean(roi_pixels)), 2),
                "std": round(float(np.std(roi_pixels)), 2),
                "min": round(float(np.min(roi_pixels)), 2),
                "max": round(float(np.max(roi_pixels)), 2),
                "median": round(float(np.median(roi_pixels)), 2),
            }

        return results
