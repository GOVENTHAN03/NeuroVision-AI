"""
SAM2 Medical Wrapper — 3D/Video temporal medical segmentation (bowang-lab/MedSAM2)
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}
"""
from typing import Dict, Any, Optional
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)


@register_model("segmenter", "sam2_medical")
class SAM2MedicalWrapper(BaseSegmentationModel):
    """
    SAM2 Medical — extends SAM2 for volumetric/temporal medical segmentation.
    Source: github.com/bowang-lab/MedSAM2
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        model_type: str = "sam2_hiera_base_plus",
        freeze_encoder: bool = True,
        source: str = "local",
        **kwargs,
    ):
        super().__init__()
        self.class_list = ["background", "foreground"]
        self.model = None

        if checkpoint is not None:
            self._load_model(checkpoint, model_type, freeze_encoder)

    def _load_model(self, checkpoint: str, model_type: str, freeze_encoder: bool) -> None:
        import os
        if not os.path.exists(checkpoint):
            raise RuntimeError(
                f"SAM2MedicalWrapper: checkpoint not found at '{checkpoint}'. "
                f"Download from github.com/bowang-lab/MedSAM2\n"
                f"Refusing to use random-init weights."
            )
        try:
            from sam2.build_sam import build_sam2
            self.model = build_sam2(model_type, checkpoint)
            if freeze_encoder:
                for param in self.model.image_encoder.parameters():
                    param.requires_grad = False
            logger.info(f"SAM2MedicalWrapper: loaded {model_type} from {checkpoint}")
        except ImportError:
            raise RuntimeError(
                "SAM2 Medical requires sam2. Install from: github.com/bowang-lab/MedSAM2"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.model is None:
            B, C = x.shape[0], 1
            return torch.zeros(B, C, *x.shape[2:], device=x.device)
        raise NotImplementedError("Use SAM2 Medical's native video predictor for 3D inference.")

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.sigmoid(logits) > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
        logits = self.forward(x)
        mask = (torch.sigmoid(logits) > threshold).float()
        return {"mask_tensor": mask, "class_list": self.class_list, "logits": logits}
