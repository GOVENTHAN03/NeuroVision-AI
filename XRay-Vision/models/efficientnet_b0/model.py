"""EfficientNetB0 model for X-ray analysis."""

from __future__ import annotations

import torch
import torch.nn as nn


class EfficientNetB0Model(XRayVisionModel):
    """EfficientNetB0 model adapted for chest X-ray analysis."""

    def __init__(self, num_classes: int = 14) -> None:
        super().__init__(num_classes)
        self.backbone = torch.hub.load('rwightman/gen-pytorch', 'efficientnet_b0', pretrained=False)
        self.classifier = nn.Linear(self.backbone.classifier.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        return self.classifier(x)