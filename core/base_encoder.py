"""
Abstract Base Interface for Foundation Model Vision Encoders.
Enforces a uniform contract for RAD-DINO, BiomedCLIP, DINOv2, ViT, ConvNeXt, EfficientNetV2, DenseNet121, ResNet50, and Swin.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Union, Tuple, Optional
import torch
import torch.nn as nn


class BaseFoundationEncoder(nn.Module, ABC):
    """
    Abstract interface for all foundation vision encoders in NeuroVision AI.
    """

    @abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract spatial or pooled feature representations from input image tensor.
        """
        pass

    @abstractmethod
    def get_embedding_dim(self) -> int:
        """
        Return the dimension size of the final output feature embedding vector.
        """
        pass

    def freeze(self) -> None:
        """
        Freeze backbone parameters for linear probing or transfer learning.
        """
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """
        Unfreeze backbone parameters for end-to-end fine-tuning.
        """
        for param in self.parameters():
            param.requires_grad = True
