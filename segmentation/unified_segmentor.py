"""
Unified Segmentation Model Class implementing BaseSegmentationModel interface.
Wraps SwinUNETR, nnUNet v2, UNet, UNet++, Attention UNet, DynUNet, SegResNet, MedSAM, and SAM2.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.segmentation.unet_models import build_segmentation_model
from medical_ai.segmentation.sam_adapter import MedSAMAdapter

logger = logging.getLogger(__name__)


class UnifiedSegmentor(BaseSegmentationModel):
    """
    Unified segmentation model wrapper enforcing BaseSegmentationModel interface.
    """

    def __init__(
        self,
        model_name: str = "unet",
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        interactive_prompt: bool = False
    ):
        super().__init__()
        self.model_name = model_name
        self.spatial_dims = spatial_dims

        if interactive_prompt:
            self.model = MedSAMAdapter(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=out_channels)
        else:
            self.model = build_segmentation_model(
                model_name=model_name,
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        logits = self.forward(x)
        if logits.shape[1] > 1:
            return torch.argmax(logits, dim=1, keepdim=True)
        return (torch.sigmoid(logits) > threshold).float()
