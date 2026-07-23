"""
DETR Wrapper — Facebook DETR via HuggingFace Hub (default/cheapest detector)
Shared output schema: {"boxes": List[Dict], "labels": List[int], "scores": List[float]}
Every detector returns this schema regardless of which model is underneath.
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)


@register_model("detector", "detr")
class DETRWrapper(BaseObjectDetector):
    """
    Wraps DETR via HuggingFace transformers.
    checkpoint: "facebook/detr-resnet-50" or local path.
    """

    # Shared detection output schema
    OUTPUT_SCHEMA = {"boxes": list, "labels": list, "scores": list}

    def __init__(
        self,
        checkpoint: str = "facebook/detr-resnet-50",
        source: str = "huggingface",
        num_classes: int = 14,
        confidence_threshold: float = 0.25,
        **kwargs,
    ):
        super().__init__()
        self.confidence_threshold = confidence_threshold
        self.num_classes = num_classes

        try:
            from transformers import DetrForObjectDetection, DetrImageProcessor
            self.processor = DetrImageProcessor.from_pretrained(checkpoint)
            self.model = DetrForObjectDetection.from_pretrained(checkpoint)
            self.model.eval()
            logger.info(f"DETRWrapper: loaded from {checkpoint}")
        except ImportError:
            raise RuntimeError("transformers is required for DETRWrapper: pip install transformers")
        except Exception as e:
            raise RuntimeError(
                f"DETRWrapper: failed to load checkpoint '{checkpoint}': {e}\n"
                f"Refusing to use random-init weights."
            ) from e

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs = self.model(pixel_values=x)
        return {"logits": outputs.logits, "pred_boxes": outputs.pred_boxes}

    def predict_boxes(
        self, x: torch.Tensor, confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Returns list of detections per image, each with:
            {"box": [x1,y1,x2,y2], "label": int, "score": float}
        """
        thresh = confidence_threshold or self.confidence_threshold
        with torch.no_grad():
            outputs = self.model(pixel_values=x)
            # target_sizes needed for rescaling; use dummy if not available
            target_sizes = torch.tensor([[x.shape[-2], x.shape[-1]]] * x.shape[0])
            results = self.processor.post_process_object_detection(
                outputs, threshold=thresh, target_sizes=target_sizes
            )
        detections = []
        for r in results:
            for score, label, box in zip(r["scores"], r["labels"], r["boxes"]):
                detections.append({
                    "box": box.tolist(),
                    "label": int(label.item()),
                    "score": float(score.item()),
                })
        return detections

    def predict(self, x: torch.Tensor, confidence_threshold: Optional[float] = None) -> Dict[str, Any]:
        """Shared detection output schema used by the pipeline orchestrator."""
        detections = self.predict_boxes(x, confidence_threshold)
        return {
            "boxes": [d["box"] for d in detections],
            "labels": [d["label"] for d in detections],
            "scores": [d["score"] for d in detections],
        }
