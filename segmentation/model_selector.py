"""
Automatic Segmentation Model Selector based on Modality, Spatial Dimensions, and Dataset Task.
Selects optimal architecture (SwinUNETR, nnUNet v2, SegResNet, MedSAM, or UNet).
"""

from typing import Dict, Any, Optional
import torch.nn as nn
import logging

from medical_ai.segmentation.unet_models import build_segmentation_model
from medical_ai.segmentation.sam_adapter import MedSAMAdapter

logger = logging.getLogger(__name__)


class AutoSegmentationSelector:
    """
    Automated selector for segmentation network architectures.
    """

    @staticmethod
    def select_model(
        modality: str = "ct",
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        interactive_prompt: bool = False
    ) -> nn.Module:
        """
        Automatically select and instantiate optimal segmentation architecture.
        """
        modality_lower = modality.lower()

        if interactive_prompt:
            logger.info("Auto-selecting MedSAM interactive prompt adapter.")
            return MedSAMAdapter(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=out_channels)

        if spatial_dims == 3 and modality_lower in ["ct", "mri"]:
            logger.info(f"Auto-selecting SwinUNETR / SegResNet 3D model for {modality_lower.upper()}.")
            return build_segmentation_model(
                model_name="swinunetr",
                spatial_dims=3,
                in_channels=in_channels,
                out_channels=out_channels
            )
        else:
            logger.info(f"Auto-selecting 2D UNet / SegResNet for {modality_lower.upper()} (dims={spatial_dims}).")
            return build_segmentation_model(
                model_name="unet",
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels
            )
