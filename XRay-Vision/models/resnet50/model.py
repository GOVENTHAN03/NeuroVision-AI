"""ResNet50 model for X-ray analysis."""

from __future__ import annotations

import torch
import torch.nn as nn


class ResNet50Model(XRayVisionModel):
    """ResNet50 model adapted for chest X-ray analysis."""

    def __init__(self, num_classes: int = 14) -> None:
        super().__init__(num_classes)
        self.backbone = torch.hub.load("pytorch/vision:v0.10.0", "resnet50", pretrained=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)