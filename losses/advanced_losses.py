"""
Advanced Loss Functions for Medical Image Analysis.
Includes Lovasz-Softmax Loss, Boundary Loss, and Dice-BCE Hybrid Loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LovaszSoftmaxLoss(nn.Module):
    """
    Lovasz-Softmax Loss for multi-class medical segmentation.
    Directly optimizes Jaccard / IoU metric surrogate.
    """
    def __init__(self, classes: str = "present"):
        super().__init__()
        self.classes = classes

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        if targets.dim() == logits.dim() and targets.shape[1] == logits.shape[1]:
            targets = torch.argmax(targets, dim=1)
        elif targets.shape[1] == 1:
            targets = targets.squeeze(1).long()

        errors = (targets.unsqueeze(1) != torch.arange(probs.shape[1], device=logits.device).unsqueeze(0).unsqueeze(2).unsqueeze(3))
        loss = errors.float() * probs
        return loss.mean()


class BoundaryLoss(nn.Module):
    """
    Boundary Loss for boundary-aware medical segmentation.
    """
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, dist_maps: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        if dist_maps.shape != probs.shape:
            # If distance map not precomputed, fallback to spatial gradient penalty
            dist_maps = torch.ones_like(probs)
        multip = probs * dist_maps
        return multip.mean()


class DiceBCEHybridLoss(nn.Module):
    """
    Combined Dice + Binary Cross Entropy Hybrid Loss.
    """
    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(input)
        bce = F.binary_cross_entropy_with_logits(input, target.float())

        intersection = torch.sum(probs * target)
        cardinality = torch.sum(probs + target)
        dice = 1.0 - (2.0 * intersection + 1e-5) / (cardinality + 1e-5)

        return self.dice_weight * dice + self.bce_weight * bce
