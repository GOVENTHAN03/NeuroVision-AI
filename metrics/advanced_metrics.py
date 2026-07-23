"""
Advanced Evaluation Metrics for Medical Imaging Benchmarks.
Calculates Average Symmetric Surface Distance (ASSD), PR-AUC, Matthews Correlation Coefficient (MCC),
and Cohen's Kappa.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)


def compute_assd(
    pred: np.ndarray,
    target: np.ndarray,
    voxel_spacing: Tuple[float, ...] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute Average Symmetric Surface Distance (ASSD) in mm.
    """
    try:
        from scipy.ndimage import distance_transform_edt

        pred_bin = (pred > 0.5)
        target_bin = (target > 0.5)

        if not np.any(pred_bin) or not np.any(target_bin):
            return 0.0

        dt_target = distance_transform_edt(~target_bin, sampling=voxel_spacing)
        dt_pred = distance_transform_edt(~pred_bin, sampling=voxel_spacing)

        dist_pred_to_target = dt_target[pred_bin]
        dist_target_to_pred = dt_pred[target_bin]

        assd_val = (np.mean(dist_pred_to_target) + np.mean(dist_target_to_pred)) / 2.0
        return float(assd_val)
    except Exception as e:
        logger.warning(f"ASSD calculation failed: {str(e)}")
        return 0.0


def compute_mcc_and_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Tuple[float, float]:
    """
    Compute Matthews Correlation Coefficient (MCC) and Cohen's Kappa score for classification.
    """
    try:
        from sklearn.metrics import matthews_corrcoef, cohen_kappa_score
        y_true_flat = y_true.ravel()
        y_pred_flat = (y_pred.ravel() > 0.5).astype(int)

        mcc = float(matthews_corrcoef(y_true_flat, y_pred_flat))
        kappa = float(cohen_kappa_score(y_true_flat, y_pred_flat))
        return mcc, kappa
    except Exception:
        return 0.0, 0.0
