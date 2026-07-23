"""
MedSAM Wrapper — Box-prompted Segmentation (bowang-lab/MedSAM)
Fine-tune only the mask decoder; keep ViT image encoder frozen.
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}
"""
from typing import Dict, Any, Optional, List
import os
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)


@register_model("segmenter", "medsam")
class MedSAMWrapper(BaseSegmentationModel):
    """
    Wraps MedSAM for box-prompted medical image segmentation.

    checkpoint: path to medsam_vit_b.pth (download from bowang-lab/MedSAM)
    freeze_encoder: True (recommended) — only train the mask decoder
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        model_type: str = "vit_b",
        freeze_encoder: bool = True,
        source: str = "local",
        **kwargs,
    ):
        super().__init__()
        self.class_list = ["background", "foreground"]
        self.model_type = model_type
        self.freeze_encoder_flag = freeze_encoder
        self.model = None

        if checkpoint is not None:
            self._load_model(checkpoint)
        # If no checkpoint, the wrapper is in stub mode (for contract test shape-checking)
        logger.info(
            f"MedSAMWrapper: initialized. "
            f"{'Checkpoint loaded.' if checkpoint else 'No checkpoint — stub mode.'}"
        )

    def _load_model(self, checkpoint: str) -> None:
        if not os.path.exists(checkpoint):
            raise RuntimeError(
                f"MedSAMWrapper: checkpoint not found at '{checkpoint}'. "
                f"Download from https://github.com/bowang-lab/MedSAM\n"
                f"Refusing to use random-init weights."
            )
        try:
            from segment_anything import sam_model_registry
            self.model = sam_model_registry[self.model_type](checkpoint=checkpoint)
            if self.freeze_encoder_flag:
                for param in self.model.image_encoder.parameters():
                    param.requires_grad = False
            logger.info(f"MedSAMWrapper: loaded from {checkpoint}")
        except ImportError:
            raise RuntimeError(
                "MedSAMWrapper requires segment_anything. "
                "Install with: pip install git+https://github.com/facebookresearch/segment-anything.git"
            )

    def forward(self, x: torch.Tensor, boxes: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: image tensor (B, C, H, W)
            boxes: bounding box prompts (B, 4) in xyxy format; if None, uses full-image box
        Returns:
            raw mask logits (B, 1, H, W)
        """
        if self.model is None:
            # Stub mode — return zeros (for schema testing only)
            B, C, H, W = x.shape
            return torch.zeros(B, 1, H, W, device=x.device)

        B, C, H, W = x.shape
        if boxes is None:
            boxes = torch.tensor([[0, 0, W, H]], dtype=torch.float32, device=x.device).repeat(B, 1)

        image_embeddings = self.model.image_encoder(x)
        sparse_embeddings, dense_embeddings = self.model.prompt_encoder(
            points=None, boxes=boxes.unsqueeze(1), masks=None
        )
        logits, _ = self.model.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )
        return logits

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.sigmoid(logits) > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5, boxes: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        logits = self.forward(x, boxes=boxes)
        mask = (torch.sigmoid(logits) > threshold).float()
        return {"mask_tensor": mask, "class_list": self.class_list, "logits": logits}
