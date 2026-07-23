"""
SegResNet Wrapper — MONAI monai.networks.nets.SegResNet
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)

try:
    from monai.networks.nets import SegResNet
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


@register_model("segmenter", "segresnet")
class SegResNetWrapper(BaseSegmentationModel):
    """MONAI SegResNet — good baseline for brain tumor segmentation ensembles."""

    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 1,
        out_channels: int = 2,
        init_filters: int = 16,
        checkpoint: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        if not MONAI_AVAILABLE:
            raise RuntimeError("MONAI is required for SegResNetWrapper.")

        self.model = SegResNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            init_filters=init_filters,
        )
        self.out_channels = out_channels
        self.class_list = [f"class_{i}" for i in range(out_channels)]

        if checkpoint:
            self._load_checkpoint(checkpoint)

    def _load_checkpoint(self, path: str) -> None:
        import os
        if not os.path.exists(path):
            raise RuntimeError(f"SegResNetWrapper: checkpoint not found at '{path}'.")
        state = torch.load(path, map_location="cpu")
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state)
        logger.info(f"SegResNetWrapper: loaded checkpoint from {path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            return (probs[:, 1:] > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        mask = (probs[:, 1:] > threshold).float()
        return {"mask_tensor": mask, "class_list": self.class_list, "logits": logits}
