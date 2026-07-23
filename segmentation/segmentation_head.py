"""
Modular Segmentation Head wrapper for Medical AI Foundation Models.
Transforms output features/logits into probability maps or multi-class masks.
"""

from typing import Optional
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class SegmentationHead(nn.Module):
    """
    Segmentation output adapter for 2D/3D networks.
    Applies optional 1x1 / 1x1x1 output convolution and activation (Sigmoid / Softmax).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        is_3d: bool = True,
        activation: Optional[str] = "softmax" # "softmax", "sigmoid", or None
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.activation_type = activation.lower() if activation else None

        conv_cls = nn.Conv3d if is_3d else nn.Conv2d
        self.conv = conv_cls(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, return_probabilities: bool = False) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input feature volume (B, C, H, W) or (B, C, D, H, W)
            return_probabilities: If True, applies activation function to return [0, 1] maps.
        """
        logits = self.conv(x)

        if not return_probabilities or self.activation_type is None:
            return logits

        if self.activation_type == "softmax":
            return torch.softmax(logits, dim=1)
        elif self.activation_type == "sigmoid":
            return torch.sigmoid(logits)
        else:
            return logits
