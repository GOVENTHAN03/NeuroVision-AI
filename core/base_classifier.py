"""
Abstract Base Interface for Medical Disease Classification Models.
Enforces a uniform contract for DenseNet121, ConvNeXt, ViT, EfficientNetV2, Swin, ResNet50, and Ensemble inference.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import torch
import torch.nn as nn


class BaseClassifier(nn.Module, ABC):
    """
    Abstract interface for medical disease classifiers and ensemble models.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning raw class logits.
        """
        pass

    @abstractmethod
    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return calibrated probability distribution over target diseases.
        """
        pass
