"""
2D and 3D Segmentation Model Implementations for Medical Image Analysis.
Supports MONAI UNet, SegResNet, SwinUNETR, and custom PyTorch UNet backbones.
"""

from typing import Sequence, Tuple, Union, Optional
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

try:
    from monai.networks.nets import UNet, SegResNet, SwinUNETR
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    logger.warning("MONAI not installed or unavailable. Using native PyTorch UNet fallback.")


class BasicConvBlock(nn.Module):
    """Basic Double Convolution block for 2D/3D PyTorch fallback UNet."""
    def __init__(self, in_channels: int, out_channels: int, is_3d: bool = False):
        super().__init__()
        conv_cls = nn.Conv3d if is_3d else nn.Conv2d
        norm_cls = nn.BatchNorm3d if is_3d else nn.BatchNorm2d

        self.block = nn.Sequential(
            conv_cls(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm_cls(out_channels),
            nn.ReLU(inplace=True),
            conv_cls(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            norm_cls(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class NativeUNet(nn.Module):
    """
    Standard PyTorch 2D/3D UNet implementation as fallback or lightweight segmentation network.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 2,
        features: Tuple[int, ...] = (32, 64, 128, 256),
        is_3d: bool = False
    ):
        super().__init__()
        self.is_3d = is_3d
        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()

        pool_cls = nn.MaxPool3d if is_3d else nn.MaxPool2d
        conv_trans_cls = nn.ConvTranspose3d if is_3d else nn.ConvTranspose2d

        # Encoder path
        curr_in = in_channels
        for f in features:
            self.encoder.append(BasicConvBlock(curr_in, f, is_3d=is_3d))
            curr_in = f

        self.pool = pool_cls(kernel_size=2, stride=2)
        self.bottleneck = BasicConvBlock(features[-1], features[-1] * 2, is_3d=is_3d)

        # Decoder path
        rev_features = list(reversed(features))
        curr_in = features[-1] * 2
        for f in rev_features:
            self.decoder.append(conv_trans_cls(curr_in, f, kernel_size=2, stride=2))
            self.decoder.append(BasicConvBlock(f * 2, f, is_3d=is_3d))
            curr_in = f

        conv_out_cls = nn.Conv3d if is_3d else nn.Conv2d
        self.final_conv = conv_out_cls(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip_connections = []
        out = x

        for enc in self.encoder:
            out = enc(out)
            skip_connections.append(out)
            out = self.pool(out)

        out = self.bottleneck(out)
        skip_connections = skip_connections[::-1]

        for i in range(0, len(self.decoder), 2):
            up = self.decoder[i](out)
            skip = skip_connections[i // 2]
            # Match spatial dimensions if needed
            if up.shape != skip.shape:
                diff = [skip.shape[d] - up.shape[d] for d in range(2, skip.dim())]
                pad = []
                for p in reversed(diff):
                    pad.extend([p // 2, p - p // 2])
                up = nn.functional.pad(up, pad)
            concat = torch.cat((skip, up), dim=1)
            out = self.decoder[i + 1](concat)

        return self.final_conv(out)


def build_segmentation_model(
    model_name: str = "unet",
    spatial_dims: int = 3,
    in_channels: int = 1,
    out_channels: int = 2,
    img_size: Sequence[int] = (96, 96, 96),
    feature_size: int = 16,
) -> nn.Module:
    """
    Factory function for instantiating 2D/3D segmentation models.

    Args:
        model_name: "unet", "segresnet", or "swinunetr"
        spatial_dims: 2 for 2D images, 3 for 3D volumes
        in_channels: Number of input image channels (e.g. 1 for CT/MRI, 3 for RGB)
        out_channels: Number of target segmentation classes
        img_size: Spatial shape of input volume (required for SwinUNETR)
        feature_size: Base feature dimension
    """
    name_lower = model_name.lower()

    if MONAI_AVAILABLE:
        if name_lower == "unet":
            return UNet(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels,
                channels=(feature_size, feature_size * 2, feature_size * 4, feature_size * 8, feature_size * 16),
                strides=(2, 2, 2, 2),
                num_res_units=2,
            )
        elif name_lower == "segresnet":
            return SegResNet(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=out_channels,
                init_filters=feature_size,
                blocks_down=[1, 2, 2, 4],
                blocks_up=[1, 1, 1],
            )
        elif name_lower == "swinunetr":
            return SwinUNETR(
                img_size=tuple(img_size) if len(img_size) == spatial_dims else (96, 96, 96),
                in_channels=in_channels,
                out_channels=out_channels,
                feature_size=feature_size,
                use_checkpoint=True
            )

    logger.info(f"Using NativeUNet fallback for {model_name} (spatial_dims={spatial_dims})")
    is_3d = (spatial_dims == 3)
    return NativeUNet(
        in_channels=in_channels,
        out_channels=out_channels,
        features=(feature_size, feature_size * 2, feature_size * 4, feature_size * 8),
        is_3d=is_3d
    )
