"""XRay-Vision: Model definitions and loading logic."""

from __future__ import annotations

import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional


class XRayVisionModel(nn.Module):
    """Base model class for X-ray vision analysis."""

    def __init__(self, num_classes: int = 14) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the model."""
        raise NotImplementedError("Subclasses must implement forward method")


def load_model(
    model_name: str,
    weights_path: Optional[str | Path] = None,
    device: str = "cpu",
) -> torch.nn.Module:
    """Load a pre-trained X-ray analysis model."""
    model_dir = Path(__file__).parent / "models" / model_name

    if model_name == "resnet50":
        from .models.resnet50.model import ResNet50Model
        model = ResNet50Model(num_classes=14)
    elif model_name == "chexnet":
        from .models.chexnet.model import CheXNetModel
        model = CheXNetModel(num_classes=14)
    elif model_name == "efficientnet_b0":
        from .models.efficientnet_b0.model import EfficientNetB0Model
        model = EfficientNetB0Model(num_classes=14)
    elif model_name == "swin_unetr":
        from .models.swin_unetr.model import SwinUNETRModel
        model = SwinUNETRModel(num_classes=14)
    elif model_name == "ported_kaggle_cnn":
        from .models.ported_kaggle_cnn.model import PortedKaggleCNNModel
        model = PortedKaggleCNNModel(num_classes=14)
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Load weights if provided
    if weights_path:
        weights_path = Path(weights_path)
        if weights_path.exists():
            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict)
            print(f"Loaded weights from {weights_path}")
        else:
            print(f"Warning: Weights file not found at {weights_path}")

    model.to(device)
    model.eval()
    return model