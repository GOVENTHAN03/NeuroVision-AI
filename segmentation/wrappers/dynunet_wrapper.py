"""
DynUNet Wrapper — MONAI monai.networks.nets.DynUNet (nnUNet-inspired dynamic architecture)
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)

try:
    from monai.networks.nets import DynUNet
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


@register_model("segmenter", "dynunet")
class DynUNetWrapper(BaseSegmentationModel):
    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        kernel_size: List = None,
        strides: List = None,
        upsample_kernel_size: List = None,
        checkpoint: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        if not MONAI_AVAILABLE:
            raise RuntimeError("MONAI is required for DynUNetWrapper.")

        if kernel_size is None:
            kernel_size = [[3,3,3],[3,3,3],[3,3,3],[3,3,3],[3,3,3]]
        if strides is None:
            strides = [[1,1,1],[2,2,2],[2,2,2],[2,2,2],[2,2,2]]
        if upsample_kernel_size is None:
            upsample_kernel_size = [[2,2,2],[2,2,2],[2,2,2],[2,2,2]]

        self.model = DynUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            strides=strides,
            upsample_kernel_size=upsample_kernel_size,
        )
        self.out_channels = out_channels
        self.class_list = [f"class_{i}" for i in range(out_channels)]

        if checkpoint:
            self._load_checkpoint(checkpoint)

    def _load_checkpoint(self, path: str) -> None:
        import os
        if not os.path.exists(path):
            raise RuntimeError(f"DynUNetWrapper: checkpoint not found at '{path}'.")
        state = torch.load(path, map_location="cpu")
        self.model.load_state_dict(state)
        logger.info(f"DynUNetWrapper: loaded from {path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            return (torch.softmax(self.forward(x), dim=1)[:, 1:] > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
        logits = self.forward(x)
        mask = (torch.softmax(logits, dim=1)[:, 1:] > threshold).float()
        return {"mask_tensor": mask, "class_list": self.class_list, "logits": logits}
