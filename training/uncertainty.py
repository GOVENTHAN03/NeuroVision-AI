"""
Uncertainty Quantification — Monte Carlo Dropout + Deep Ensemble

Raw softmax confidence is known to be poorly calibrated on its own and should NOT
be the only uncertainty signal. This module provides:
  - MC-dropout inference: enables dropout at inference time, runs N forward passes
  - Deep ensemble uncertainty: aggregates predictions from multiple checkpoints
  - Abstain logic: returns "uncertain — refer to clinician" when uncertainty exceeds threshold
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np
import logging

logger = logging.getLogger(__name__)

ABSTAIN_LABEL = "uncertain — refer to clinician"


def enable_dropout(model: nn.Module) -> None:
    """Enable dropout layers at inference time (for MC-dropout)."""
    for module in model.modules():
        if isinstance(module, nn.Dropout) or isinstance(module, nn.Dropout2d):
            module.train()


def mc_dropout_predict(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int = 20,
    confidence_threshold: float = 0.5,
    softmax_dim: int = 1,
) -> Dict[str, Any]:
    """
    Monte Carlo dropout uncertainty estimation.

    Sets dropout layers to train mode while keeping batch norm in eval,
    runs n_samples forward passes, and computes mean + variance of probabilities.

    Returns:
        {
            "mean_probs":        (B, C) mean predicted probabilities
            "std_probs":         (B, C) standard deviation across MC samples
            "predicted_class":   (B,)  argmax of mean_probs
            "confidence":        (B,)  max probability (calibrate this separately)
            "uncertainty":       (B,)  mean of per-sample std (higher = more uncertain)
            "abstain":           (B,)  bool — True if uncertainty > threshold
        }
    """
    model.eval()
    enable_dropout(model)

    all_probs = []
    with torch.no_grad():
        for _ in range(n_samples):
            logits = model(x)
            if isinstance(logits, dict):
                logits = logits.get("logits", list(logits.values())[0])
            probs = torch.softmax(logits, dim=softmax_dim)
            all_probs.append(probs.unsqueeze(0))

    all_probs = torch.cat(all_probs, dim=0)  # (n_samples, B, C)
    mean_probs = all_probs.mean(dim=0)       # (B, C)
    std_probs = all_probs.std(dim=0)         # (B, C)

    predicted_class = mean_probs.argmax(dim=1)          # (B,)
    confidence = mean_probs.max(dim=1).values           # (B,)
    uncertainty = std_probs.mean(dim=1)                 # (B,) — scalar uncertainty per sample

    abstain = (confidence < confidence_threshold) | (uncertainty > (1.0 - confidence_threshold))

    logger.debug(
        f"MC-Dropout ({n_samples} samples): "
        f"mean confidence={confidence.mean():.3f}, "
        f"abstain_rate={abstain.float().mean():.2%}"
    )

    return {
        "mean_probs": mean_probs.cpu().numpy(),
        "std_probs": std_probs.cpu().numpy(),
        "predicted_class": predicted_class.cpu().numpy(),
        "confidence": confidence.cpu().numpy(),
        "uncertainty": uncertainty.cpu().numpy(),
        "abstain": abstain.cpu().numpy(),
        "abstain_label": ABSTAIN_LABEL,
    }


def deep_ensemble_predict(
    models: List[nn.Module],
    x: torch.Tensor,
    confidence_threshold: float = 0.5,
    softmax_dim: int = 1,
) -> Dict[str, Any]:
    """
    Deep ensemble uncertainty estimation.
    Run inference across architecturally different models and aggregate.
    Typically buys a few genuine accuracy points + meaningfully better uncertainty calibration
    vs. a single model.

    Args:
        models: List of independently trained model instances
        x: Input tensor

    Returns: Same schema as mc_dropout_predict
    """
    if len(models) < 2:
        raise ValueError("Deep ensemble requires at least 2 models.")

    all_probs = []
    for model in models:
        model.eval()
        with torch.no_grad():
            logits = model(x)
            if isinstance(logits, dict):
                logits = logits.get("logits", list(logits.values())[0])
            probs = torch.softmax(logits, dim=softmax_dim)
            all_probs.append(probs.unsqueeze(0))

    all_probs = torch.cat(all_probs, dim=0)
    mean_probs = all_probs.mean(dim=0)
    std_probs = all_probs.std(dim=0)

    predicted_class = mean_probs.argmax(dim=1)
    confidence = mean_probs.max(dim=1).values
    uncertainty = std_probs.mean(dim=1)
    abstain = (confidence < confidence_threshold) | (uncertainty > (1.0 - confidence_threshold))

    return {
        "mean_probs": mean_probs.cpu().numpy(),
        "std_probs": std_probs.cpu().numpy(),
        "predicted_class": predicted_class.cpu().numpy(),
        "confidence": confidence.cpu().numpy(),
        "uncertainty": uncertainty.cpu().numpy(),
        "abstain": abstain.cpu().numpy(),
        "abstain_label": ABSTAIN_LABEL,
        "n_ensemble_members": len(models),
    }


def should_abstain(confidence: float, uncertainty: float, threshold: float = 0.5) -> bool:
    """
    Simple abstain decision for a single prediction.
    When a prediction sits near the decision boundary or confidence is low,
    the system returns ABSTAIN_LABEL, not a forced guess.
    """
    return confidence < threshold or uncertainty > (1.0 - threshold)
