"""
Abstract Base Interface for Medical Segmentation Models.
Enforces a uniform contract for SwinUNETR, nnUNet v2, UNet, UNet++, Attention UNet, DynUNet, SegResNet, MedSAM, and SAM2.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, Optional
import torch
import torch.nn as nn


class BaseSegmentationModel(nn.Module, ABC):
    """
    Abstract interface for all 2D and 3D medical image segmentation models.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning raw spatial segmentation logits.
        """
        pass

    @abstractmethod
    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Run inference and return binary or multi-class probability mask tensor.
        """
        pass
