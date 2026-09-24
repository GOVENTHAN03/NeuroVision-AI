"""Swin-UNETR model for X-ray segmentation analysis."""

from __future__ import annotations

import torch
import torch.nn as nn


class SwinUNETRModel(XRayVisionModel):
    """Swin-UNETR model adapted for chest X-ray segmentation."""

    def __init__(self, num_classes: int = 14) -> None:
        super().__init__(num_classes)
        self.backbone = torch.hub.load(' Project/Swin-UNETR', 'swin_unetr', pretrained=False)
        self.segmentation_head = nn.Conv2d(self.backbone.head.in_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.segmentation_head(features)