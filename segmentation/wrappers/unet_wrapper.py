"""
UNet Wrapper — MONAI monai.networks.nets.UNet
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)

try:
    from monai.networks.nets import UNet
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False
    logger.warning("MONAI not available. UNetWrapper will raise on instantiation.")


@register_model("segmenter", "unet")
class UNetWrapper(BaseSegmentationModel):
    """
    Wraps MONAI UNet. Returns shared segmentation schema.
    All pipeline code uses this schema — never branches on which model is loaded.
    """

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        features: tuple = (16, 32, 64, 128, 256, 32),
        checkpoint: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        if not MONAI_AVAILABLE:
            raise RuntimeError(
                "MONAI is required for UNetWrapper. Run: pip install monai"
            )

        self.model = UNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=features[:-1],
            strides=[2] * (len(features) - 2),
        )
        self.out_channels = out_channels
        self.class_list = [f"class_{i}" for i in range(out_channels)]

        if checkpoint:
            self._load_checkpoint(checkpoint)

    def _load_checkpoint(self, path: str) -> None:
        import os
        if not os.path.exists(path):
            raise RuntimeError(
                f"UNetWrapper: checkpoint not found at '{path}'. "
                f"Refusing to use random-init weights."
            )
        state = torch.load(path, map_location="cpu")
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state)
        logger.info(f"UNetWrapper: loaded checkpoint from {path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_mask(
        self, x: torch.Tensor, threshold: float = 0.5
    ) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            return (probs[:, 1:] > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Shared segmentation output schema required by the pipeline orchestrator.
        Returns:
            {
                "mask_tensor": (B, C, *spatial) binary mask,
                "class_list":  list of class name strings,
                "logits":      raw logits for downstream calibration,
            }
        """
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        mask = (probs[:, 1:] > threshold).float()
        return {
            "mask_tensor": mask,
            "class_list": self.class_list,
            "logits": logits,
        }
