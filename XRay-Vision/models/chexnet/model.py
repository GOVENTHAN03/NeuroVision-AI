"""CheXNet model for X-ray analysis."""

from __future__ import annotations

import torch
import torch.nn as nn


class CheXNetModel(XRayVisionModel):
    """CheXNet model adapted for chest X-ray analysis."""

    def __init__(self, num_classes: int = 14) -> None:
        super().__init__(num_classes)
        self.features = nn.Sequential(
            nn.Conv2d(3, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.classifier = nn.Linear(128 * 28 * 28, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)