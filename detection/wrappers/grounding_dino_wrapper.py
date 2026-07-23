"""
GroundingDINO Wrapper — Open-vocabulary detection (IDEA-Research/GroundingDINO)
Shared output schema: {"boxes": List, "labels": List[int], "scores": List[float]}

GATED: This wrapper is disabled by default (enabled=false in config).
It raises RuntimeError if enabled=True but checkpoint or config_file is None/missing.
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)


@register_model("detector", "grounding_dino")
class GroundingDINOWrapper(BaseObjectDetector):
    """
    Open-vocabulary detector useful for flagging abnormality types
    not explicitly trained on. Requires groundingdino_swint_ogc.pth checkpoint.
    """

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        config_file: Optional[str] = None,
        enabled: bool = False,
        confidence_threshold: float = 0.35,
        text_threshold: float = 0.25,
        source: str = "local",
        **kwargs,
    ):
        super().__init__()
        self.enabled = enabled
        self.confidence_threshold = confidence_threshold
        self.text_threshold = text_threshold
        self.model = None

        if enabled:
            if checkpoint is None or config_file is None:
                raise RuntimeError(
                    "GroundingDINOWrapper: enabled=True but checkpoint or config_file is None. "
                    "Download groundingdino_swint_ogc.pth and GroundingDINO_SwinT_OGC.py "
                    "from github.com/IDEA-Research/GroundingDINO"
                )
            import os
            if not os.path.exists(checkpoint):
                raise RuntimeError(
                    f"GroundingDINOWrapper: checkpoint not found at '{checkpoint}'.\n"
                    f"Refusing to use random-init weights."
                )
            self._load_model(checkpoint, config_file)

    def _load_model(self, checkpoint: str, config_file: str) -> None:
        try:
            from groundingdino.util.inference import load_model
            self.model = load_model(config_file, checkpoint)
            logger.info(f"GroundingDINOWrapper: loaded from {checkpoint}")
        except ImportError:
            raise RuntimeError(
                "groundingdino not installed. See: github.com/IDEA-Research/GroundingDINO"
            )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if not self.enabled or self.model is None:
            return {"boxes": torch.empty(0, 4), "logits": torch.empty(0), "phrases": []}
        # GroundingDINO uses its own predict API — forward is a passthrough for schema compliance
        return {}

    def predict_boxes(
        self, x: torch.Tensor, text_prompt: str = "abnormality . lesion . tumor",
        confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        if not self.enabled or self.model is None:
            return []

        from groundingdino.util.inference import predict as gdino_predict
        import torchvision.transforms.functional as TF
        thresh = confidence_threshold or self.confidence_threshold

        # GroundingDINO expects PIL image
        from PIL import Image
        img_pil = TF.to_pil_image(x[0].cpu())

        boxes, logits, phrases = gdino_predict(
            model=self.model,
            image=img_pil,
            caption=text_prompt,
            box_threshold=thresh,
            text_threshold=self.text_threshold,
        )
        return [
            {"box": b.tolist(), "label": p, "score": float(s.item())}
            for b, s, p in zip(boxes, logits, phrases)
        ]

    def predict(self, x: torch.Tensor, confidence_threshold: Optional[float] = None) -> Dict[str, Any]:
        detections = self.predict_boxes(x, confidence_threshold=confidence_threshold)
        return {
            "boxes": [d["box"] for d in detections],
            "labels": [d["label"] for d in detections],
            "scores": [d["score"] for d in detections],
        }
