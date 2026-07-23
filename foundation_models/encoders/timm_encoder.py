from typing import Any, Dict, Optional, Tuple
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    logger.warning("timm package not installed. Using native PyTorch ConvNet encoder fallback.")


class TimmEncoder(nn.Module):
    """
    Wrapper for TIMM (PyTorch Image Models) encoders with native PyTorch fallback.
    Provides standardized access to CNN and Transformer features.
    """

    def __init__(
        self,
        model_name: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 1,
        features_only: bool = True,
        out_indices: Optional[Tuple[int, ...]] = None,
        drop_rate: float = 0.0,
        **kwargs
    ):
        super().__init__()
        self.model_name = model_name

        if TIMM_AVAILABLE:
            try:
                self.encoder = timm.create_model(
                    model_name=model_name,
                    pretrained=pretrained,
                    in_chans=in_channels,
                    features_only=features_only,
                    out_indices=out_indices,
                    drop_rate=drop_rate,
                    **kwargs
                )
                if not features_only:
                    self.encoder.reset_classifier(0)
                self.use_fallback = False
                return
            except Exception as e:
                logger.warning(f"TIMM model creation failed for '{model_name}': {str(e)}. Using fallback.")

        # Native PyTorch fallback encoder
        self.use_fallback = True
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.num_features = 64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.encoder(x)
        if self.use_fallback:
            return torch.flatten(out, 1)
        return out

    def get_embedding_dim(self) -> int:
        if not self.use_fallback and hasattr(self.encoder, "num_features"):
            return self.encoder.num_features
        return 64
