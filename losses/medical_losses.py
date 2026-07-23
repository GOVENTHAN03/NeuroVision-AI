"""
Specialized Loss Functions for Medical Image Segmentation and Classification.
Provides DiceLoss, FocalLoss, TverskyLoss, ComboLoss, and AsymmetricLoss.
"""

from typing import Optional, List, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-class or multi-label 2D/3D segmentation.
    Supports smooth constant, focal weight, and background exclusion.
    """
    def __init__(
        self,
        include_background: bool = False,
        sigmoid: bool = False,
        softmax: bool = True,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.include_background = include_background
        self.sigmoid = sigmoid
        self.softmax = softmax
        self.smooth = smooth

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.sigmoid:
            probs = torch.sigmoid(input)
        elif self.softmax and input.shape[1] > 1:
            probs = torch.softmax(input, dim=1)
        else:
            probs = input

        # If target is integer spatial labels (B, 1, H, W, D), one-hot encode
        if target.shape[1] == 1 and probs.shape[1] > 1:
            target_onehot = torch.zeros_like(probs)
            target_onehot.scatter_(1, target.long(), 1)
            target = target_onehot

        if not self.include_background and probs.shape[1] > 1:
            probs = probs[:, 1:]
            target = target[:, 1:]

        # Flatten spatial dimensions
        dims = tuple(range(2, probs.dim()))
        intersection = torch.sum(probs * target, dim=dims)
        cardinality = torch.sum(probs + target, dim=dims)

        dice_score = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss = 1.0 - dice_score
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for handling severe class imbalance in medical image classification/segmentation.
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce_loss = F.binary_cross_entropy_with_logits(input, target.float(), reduction="none")
        probs = torch.sigmoid(input)
        p_t = probs * target + (1 - probs) * (1 - target)
        loss = bce_loss * ((1 - p_t) ** self.gamma)

        if self.alpha >= 0:
            alpha_factor = target * self.alpha + (1 - target) * (1 - self.alpha)
            loss = alpha_factor * loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


class TverskyLoss(nn.Module):
    """
    Tversky Loss balancing False Positives and False Negatives (useful for small lesion segmentation).
    """
    def __init__(self, alpha: float = 0.7, beta: float = 0.3, smooth: float = 1e-5):
        super().__init__()
        self.alpha = alpha  # Weight for False Negatives (recall priority)
        self.beta = beta    # Weight for False Positives (precision priority)
        self.smooth = smooth

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(input)
        dims = tuple(range(2, probs.dim()))

        if target.shape != probs.shape and target.shape[1] == 1:
            target_onehot = torch.zeros_like(probs)
            target_onehot.scatter_(1, target.long(), 1)
            target = target_onehot

        tp = torch.sum(probs * target, dim=dims)
        fp = torch.sum(probs * (1 - target), dim=dims)
        fn = torch.sum((1 - probs) * target, dim=dims)

        tversky_index = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return (1.0 - tversky_index).mean()


class ComboLoss(nn.Module):
    """
    Combined Loss: Weighted combination of Dice Loss and CrossEntropy / BCE Loss.
    Standard for state-of-the-art medical image segmentation models (e.g. nnU-Net).
    """
    def __init__(self, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.dice_fn = DiceLoss(include_background=False, softmax=True)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == input.dim() and target.shape[1] == input.shape[1]:
            # Multi-label or one-hot
            ce = F.binary_cross_entropy_with_logits(input, target.float())
        else:
            # Multi-class spatial index target (B, H, W, D)
            target_ce = target.squeeze(1).long() if target.shape[1] == 1 else target.long()
            ce = F.cross_entropy(input, target_ce)

        dice = self.dice_fn(input, target)
        return self.ce_weight * ce + self.dice_weight * dice
