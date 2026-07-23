"""
Clinical Metrics — Rigorous evaluation metrics for medical AI

Includes:
  - Hausdorff-95 (HD95): more clinically meaningful than raw Hausdorff for tumor boundaries.
    A single outlier voxel shouldn't dominate the score.
  - Per-class sensitivity / specificity (NOT macro-averaged — macro hides rare-class failures)
  - Bootstrap confidence intervals (1000 resamples) — report CIs, never bare point estimates
  - Expected Calibration Error (imported from calibration module)
  - Volumetric similarity
  - Dice coefficient
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import logging

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Segmentation Metrics
# ─────────────────────────────────────────────────────────────────────────────

def dice_coefficient(pred: np.ndarray, target: np.ndarray, smooth: float = 1e-5) -> float:
    """Binary Dice coefficient."""
    pred = pred.astype(bool).flatten()
    target = target.astype(bool).flatten()
    intersection = (pred & target).sum()
    return float((2.0 * intersection + smooth) / (pred.sum() + target.sum() + smooth))


def hausdorff_95(pred: np.ndarray, target: np.ndarray, spacing: Optional[Tuple] = None) -> float:
    """
    95th-percentile Hausdorff Distance (HD95).

    More clinically meaningful than raw Hausdorff for tumor-boundary tasks —
    a single outlier voxel shouldn't dominate the score.

    Args:
        pred   : binary prediction mask (H, W, [D])
        target : binary ground-truth mask (H, W, [D])
        spacing: voxel spacing in mm per dimension (optional)

    Returns:
        HD95 in voxels (or mm if spacing is provided)
    """
    try:
        from scipy.spatial.distance import directed_hausdorff
    except ImportError:
        raise RuntimeError("scipy is required for HD95: pip install scipy")

    pred_pts = np.argwhere(pred > 0).astype(float)
    target_pts = np.argwhere(target > 0).astype(float)

    if len(pred_pts) == 0 or len(target_pts) == 0:
        return float("inf")

    if spacing is not None:
        spacing_arr = np.array(spacing)
        pred_pts *= spacing_arr
        target_pts *= spacing_arr

    d_pred_to_target = _pairwise_distances_to_surface(pred_pts, target_pts)
    d_target_to_pred = _pairwise_distances_to_surface(target_pts, pred_pts)
    all_distances = np.concatenate([d_pred_to_target, d_target_to_pred])

    return float(np.percentile(all_distances, 95))


def _pairwise_distances_to_surface(
    source_pts: np.ndarray, target_pts: np.ndarray
) -> np.ndarray:
    """For each point in source, compute min distance to any point in target."""
    from scipy.spatial import cKDTree
    tree = cKDTree(target_pts)
    distances, _ = tree.query(source_pts)
    return distances


def volumetric_similarity(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Volumetric Similarity = 1 - |V_pred - V_target| / (V_pred + V_target)
    Ranges from 0 (no overlap) to 1 (perfect volume match).
    """
    v_pred = pred.astype(bool).sum()
    v_target = target.astype(bool).sum()
    if v_pred + v_target == 0:
        return 1.0
    return float(1.0 - abs(v_pred - v_target) / (v_pred + v_target))


def segmentation_metrics(
    pred: np.ndarray, target: np.ndarray, spacing: Optional[Tuple] = None
) -> Dict[str, float]:
    """Compute all segmentation metrics in one call."""
    return {
        "dice": dice_coefficient(pred, target),
        "hausdorff_95": hausdorff_95(pred, target, spacing=spacing),
        "volumetric_similarity": volumetric_similarity(pred, target),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Classification Metrics — Per-Class (never macro-averaged)
# ─────────────────────────────────────────────────────────────────────────────

def per_class_sensitivity_specificity(
    pred_labels: np.ndarray,
    true_labels: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute sensitivity (recall) and specificity PER CLASS.
    Macro-averaging hides rare-class failures — always report per-class.

    Returns:
        {class_name: {"sensitivity": float, "specificity": float}}
    """
    classes = np.unique(true_labels)
    if class_names is None:
        class_names = [str(c) for c in classes]

    results = {}
    for cls, name in zip(classes, class_names):
        tp = ((pred_labels == cls) & (true_labels == cls)).sum()
        fn = ((pred_labels != cls) & (true_labels == cls)).sum()
        tn = ((pred_labels != cls) & (true_labels != cls)).sum()
        fp = ((pred_labels == cls) & (true_labels != cls)).sum()

        sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

        results[name] = {"sensitivity": sensitivity, "specificity": specificity}

    return results


def per_class_auc(
    probs: np.ndarray,
    true_labels: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, float]:
    """Per-class one-vs-rest AUC scores."""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        raise RuntimeError("scikit-learn is required: pip install scikit-learn")

    classes = list(range(probs.shape[1]))
    if class_names is None:
        class_names = [str(c) for c in classes]

    aucs = {}
    for cls, name in zip(classes, class_names):
        binary_labels = (true_labels == cls).astype(int)
        try:
            auc = roc_auc_score(binary_labels, probs[:, cls])
            aucs[name] = float(auc)
        except ValueError:
            aucs[name] = float("nan")  # Only one class present in labels

    return aucs


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap Confidence Intervals
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(
    metric_fn,
    y_pred: np.ndarray,
    y_true: np.ndarray,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
) -> Dict[str, float]:
    """
    Bootstrap resampling to compute confidence intervals for any metric function.

    "0.91 accuracy" means little without knowing if that's ±0.01 or ±0.08.
    Always report metrics with CIs, never as bare point estimates.

    Args:
        metric_fn: callable(y_pred, y_true) → float
        y_pred   : predicted labels or probabilities
        y_true   : true labels
        n_bootstrap: number of resamples (1000 is standard)
        ci       : confidence level (0.95 = 95% CI)

    Returns:
        {"point_estimate": float, "lower": float, "upper": float, "ci_level": float}
    """
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    point_estimate = metric_fn(y_pred, y_true)

    boot_scores = []
    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        try:
            score = metric_fn(y_pred[idx], y_true[idx])
            boot_scores.append(score)
        except Exception:
            continue

    lower_pct = (1.0 - ci) / 2 * 100
    upper_pct = (1.0 + ci) / 2 * 100

    return {
        "point_estimate": float(point_estimate),
        "lower": float(np.percentile(boot_scores, lower_pct)),
        "upper": float(np.percentile(boot_scores, upper_pct)),
        "ci_level": ci,
        "n_bootstrap": n_bootstrap,
    }


def format_metric_with_ci(metric_dict: Dict[str, float], decimals: int = 3) -> str:
    """Format a bootstrap CI result as a readable string."""
    pe = metric_dict["point_estimate"]
    lo = metric_dict["lower"]
    hi = metric_dict["upper"]
    ci = metric_dict["ci_level"]
    fmt = f".{decimals}f"
    return f"{pe:{fmt}} (95% CI: [{lo:{fmt}}, {hi:{fmt}}])"
