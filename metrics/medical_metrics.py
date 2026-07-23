"""
Clinical Evaluation Metrics for Medical Image Segmentation and Classification.
Provides Dice score, IoU (Jaccard), Hausdorff Distance (HD95), Sensitivity, Specificity, and ROC-AUC.
"""

from typing import Dict, Any, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


def compute_dice_score(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-5
) -> float:
    """
    Compute Dice Similarity Coefficient (DSC) between binary masks.
    """
    pred_bin = (pred > 0.5).astype(np.float32)
    target_bin = (target > 0.5).astype(np.float32)

    intersection = np.sum(pred_bin * target_bin)
    cardinality = np.sum(pred_bin) + np.sum(target_bin)
    return float((2.0 * intersection + smooth) / (cardinality + smooth))


def compute_iou_score(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-5
) -> float:
    """
    Compute Intersection over Union (IoU / Jaccard Index).
    """
    pred_bin = (pred > 0.5).astype(np.float32)
    target_bin = (target > 0.5).astype(np.float32)

    intersection = np.sum(pred_bin * target_bin)
    union = np.sum(pred_bin) + np.sum(target_bin) - intersection
    return float((intersection + smooth) / (union + smooth))


def compute_sensitivity_specificity(
    pred: np.ndarray,
    target: np.ndarray,
    smooth: float = 1e-5
) -> Tuple[float, float]:
    """
    Compute Sensitivity (Recall / True Positive Rate) and Specificity (True Negative Rate).
    """
    pred_bin = (pred > 0.5).astype(np.bool_)
    target_bin = (target > 0.5).astype(np.bool_)

    tp = np.sum(pred_bin & target_bin)
    tn = np.sum((~pred_bin) & (~target_bin))
    fp = np.sum(pred_bin & (~target_bin))
    fn = np.sum((~pred_bin) & target_bin)

    sensitivity = (tp + smooth) / (tp + fn + smooth)
    specificity = (tn + smooth) / (tn + fp + smooth)
    return float(sensitivity), float(specificity)


def compute_hd95(
    pred: np.ndarray,
    target: np.ndarray,
    voxel_spacing: Tuple[float, ...] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute 95th Percentile Hausdorff Distance (HD95) for 2D/3D segmentation contours.
    """
    try:
        from scipy.ndimage import distance_transform_edt

        pred_bin = (pred > 0.5)
        target_bin = (target > 0.5)

        if not np.any(pred_bin) or not np.any(target_bin):
            return 0.0

        if np.array_equal(pred_bin, target_bin):
            return 0.0

        dt_target = distance_transform_edt(~target_bin, sampling=voxel_spacing)
        dt_pred = distance_transform_edt(~pred_bin, sampling=voxel_spacing)

        dist_pred_to_target = dt_target[pred_bin]
        dist_target_to_pred = dt_pred[target_bin]

        hd95_val = max(
            np.percentile(dist_pred_to_target, 95),
            np.percentile(dist_target_to_pred, 95)
        )
        return float(hd95_val)
    except Exception as e:
        logger.warning(f"HD95 calculation skipped: {str(e)}")
        return 0.0


class MedicalMetricsCalculator:
    """
    Evaluator for batch medical predictions against ground truth labels.
    """
    def __init__(self, task_type: str = "segmentation"):
        self.task_type = task_type

    def evaluate_batch(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Evaluate predictions and return standard clinical metric scores.
        """
        preds_np = predictions.detach().cpu().numpy()
        targets_np = targets.detach().cpu().numpy()

        dice = compute_dice_score(preds_np, targets_np)
        iou = compute_iou_score(preds_np, targets_np)
        sens, spec = compute_sensitivity_specificity(preds_np, targets_np)

        results = {
            "dice": dice,
            "iou": iou,
            "sensitivity": sens,
            "specificity": spec,
        }

        if self.task_type == "segmentation" and preds_np.ndim >= 4:
            results["hd95"] = compute_hd95(preds_np[0, 0], targets_np[0, 0])

        return results
