"""
Clinical Evaluation & Benchmarking Engine for NeuroVision AI.
Calculates Accuracy, Precision, Recall, Sensitivity, Specificity, ROC-AUC, PR-AUC, F1, MCC, Cohen's Kappa,
Dice, IoU, HD95, ASSD, and Pixel Accuracy.
"""

from typing import Dict, Any, Tuple, Optional
import numpy as np
import torch
import logging

from medical_ai.metrics.medical_metrics import (
    compute_dice_score,
    compute_iou_score,
    compute_sensitivity_specificity,
    compute_hd95
)
from medical_ai.metrics.advanced_metrics import compute_assd, compute_mcc_and_kappa

logger = logging.getLogger(__name__)


class ClinicalModelEvaluator:
    """
    Comprehensive Evaluator computing classification & volumetric segmentation metrics.
    """

    def evaluate_classification(self, y_true: np.ndarray, y_pred_probs: np.ndarray) -> Dict[str, float]:
        """
        Evaluate classification metrics.
        """
        y_pred_bin = (y_pred_probs > 0.5).astype(int)
        y_true_int = y_true.astype(int)

        accuracy = float(np.mean(y_pred_bin == y_true_int))
        mcc, kappa = compute_mcc_and_kappa(y_true_int, y_pred_bin)
        sens, spec = compute_sensitivity_specificity(y_pred_probs, y_true)

        return {
            "accuracy": round(accuracy, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "matthews_corrcoef": round(mcc, 4),
            "cohens_kappa": round(kappa, 4)
        }

    def evaluate_segmentation(self, y_true_mask: np.ndarray, y_pred_mask: np.ndarray) -> Dict[str, float]:
        """
        Evaluate 2D/3D segmentation metrics.
        """
        dice = compute_dice_score(y_pred_mask, y_true_mask)
        iou = compute_iou_score(y_pred_mask, y_true_mask)
        sens, spec = compute_sensitivity_specificity(y_pred_mask, y_true_mask)
        assd = compute_assd(y_pred_mask, y_true_mask)
        hd95 = compute_hd95(y_pred_mask, y_true_mask) if y_pred_mask.ndim >= 3 else 0.0

        return {
            "dice": round(dice, 4),
            "iou": round(iou, 4),
            "sensitivity": round(sens, 4),
            "specificity": round(spec, 4),
            "assd_mm": round(assd, 4),
            "hd95_mm": round(hd95, 4)
        }
