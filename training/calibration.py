"""
Calibration Module — Temperature Scaling, Platt Scaling, ECE, Reliability Diagram

A model can be accurate on average and still badly overconfident on individual predictions.
Raw softmax confidence is known to be poorly calibrated and should NOT be the only signal.

This module provides:
  - TemperatureScaling: single-parameter post-hoc calibration (Guo et al., 2017)
  - PlattScaling: logistic regression on logits
  - expected_calibration_error (ECE): standard calibration metric
  - calibration_curve_data: reliability diagram data for plotting
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class TemperatureScaling(nn.Module):
    """
    Post-hoc temperature scaling.
    After training your main model, tune a single temperature parameter T on the
    validation set to minimize NLL. T > 1 → softer predictions (less confident).
    """

    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by temperature before softmax."""
        return logits / self.temperature.clamp(min=1e-4)

    def calibrate(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 50,
    ) -> float:
        """
        Fit temperature on validation logits/labels using LBFGS.
        Returns the fitted temperature value.
        """
        self.temperature.data.fill_(1.0)
        nll = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            loss = nll(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        fitted_t = float(self.temperature.item())
        logger.info(f"TemperatureScaling: fitted T = {fitted_t:.4f}")
        return fitted_t

    def calibrated_probs(self, logits: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return torch.softmax(self.forward(logits), dim=-1)


class PlattScaling(nn.Module):
    """
    Platt scaling — fits a logistic regression on top of the raw logits.
    More flexible than temperature scaling for binary classification tasks.
    """

    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.linear = nn.Linear(num_classes, num_classes)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return self.linear(logits)

    def calibrate(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        lr: float = 0.01,
        max_iter: int = 100,
    ) -> None:
        optimizer = torch.optim.LBFGS(self.parameters(), lr=lr, max_iter=max_iter)
        nll = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            loss = nll(self.forward(val_logits), val_labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        logger.info("PlattScaling: calibration complete")


def expected_calibration_error(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """
    Expected Calibration Error (ECE).

    Args:
        probs : (N, C) predicted probabilities
        labels: (N,)  integer class labels
        n_bins: number of confidence bins (15 is standard)

    Returns:
        ECE as a scalar float (lower is better; 0 = perfect calibration)
    """
    if probs.ndim == 2:
        confidence = probs.max(axis=1)
        predicted = probs.argmax(axis=1)
    else:
        confidence = probs
        predicted = (probs > 0.5).astype(int)

    correct = (predicted == labels).astype(float)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidence >= low) & (confidence < high)
        if mask.sum() == 0:
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confidence[mask].mean()
        bin_size = mask.sum() / len(labels)
        ece += bin_size * abs(bin_acc - bin_conf)

    return float(ece)


def calibration_curve_data(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> Dict[str, List[float]]:
    """
    Generate reliability diagram data (for plotting a calibration curve).

    Returns:
        {
            "mean_confidence": List[float],   # x-axis
            "fraction_correct": List[float],  # y-axis
            "bin_sizes": List[int],
        }
    """
    if probs.ndim == 2:
        confidence = probs.max(axis=1)
        predicted = probs.argmax(axis=1)
    else:
        confidence = probs
        predicted = (probs > 0.5).astype(int)

    correct = (predicted == labels).astype(float)
    bin_edges = np.linspace(0, 1, n_bins + 1)

    mean_confidence, fraction_correct, bin_sizes = [], [], []
    for low, high in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidence >= low) & (confidence < high)
        if mask.sum() == 0:
            continue
        mean_confidence.append(float(confidence[mask].mean()))
        fraction_correct.append(float(correct[mask].mean()))
        bin_sizes.append(int(mask.sum()))

    return {
        "mean_confidence": mean_confidence,
        "fraction_correct": fraction_correct,
        "bin_sizes": bin_sizes,
    }
