"""
Unified Foundation Encoder Class implementing BaseFoundationEncoder interface.
Wraps RAD-DINO, BiomedCLIP, DINOv2, ConvNeXt, EfficientNetV2, DenseNet121, ResNet50, Swin, and ViT.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import logging

from medical_ai.core.base_encoder import BaseFoundationEncoder
from medical_ai.foundation_models.encoders.foundation_factory import FoundationEncoderFactory

logger = logging.getLogger(__name__)


class UnifiedEncoder(BaseFoundationEncoder):
    """
    Unified foundation vision encoder module matching modern foundation architectures.
    Configurable dynamically via model key or Hydra configuration file.
    """

    def __init__(
        self,
        model_key: str = "rad_dino",
        pretrained: bool = True,
        in_channels: int = 3,
        **kwargs
    ):
        super().__init__()
        self.model_key = model_key
        self.encoder = FoundationEncoderFactory.create_encoder(
            model_key=model_key,
            pretrained=pretrained,
            in_channels=in_channels,
            **kwargs
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract spatial or pooled feature vector.
        """
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)

    def get_embedding_dim(self) -> int:
        if hasattr(self.encoder, "get_embedding_dim"):
            return self.encoder.get_embedding_dim()
        return 512
