"""
RT-DETR Wrapper — Ultralytics RT-DETR
Shared output schema: {"boxes": List, "labels": List[int], "scores": List[float]}
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)


@register_model("detector", "rt_detr")
class RTDETRWrapper(BaseObjectDetector):
    def __init__(
        self,
        checkpoint: str = "rtdetr-l.pt",
        source: str = "ultralytics",
        num_classes: int = 14,
        confidence_threshold: float = 0.25,
        iou_threshold: float = 0.7,
        **kwargs,
    ):
        super().__init__()
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold

        try:
            from ultralytics import RTDETR
            self.model = RTDETR(checkpoint)
            logger.info(f"RTDETRWrapper: loaded from {checkpoint}")
        except ImportError:
            raise RuntimeError("ultralytics is required: pip install ultralytics")
        except Exception as e:
            raise RuntimeError(
                f"RTDETRWrapper: failed to load '{checkpoint}': {e}\n"
                f"Refusing to use random-init weights."
            ) from e

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        results = self.model.predict(x, conf=self.confidence_threshold, verbose=False)
        return {"results": results}

    def predict_boxes(self, x: torch.Tensor, confidence_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        thresh = confidence_threshold or self.confidence_threshold
        results = self.model.predict(x, conf=thresh, iou=self.iou_threshold, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                detections.append({
                    "box": box.xyxy[0].tolist(),
                    "label": int(box.cls.item()),
                    "score": float(box.conf.item()),
                })
        return detections

    def predict(self, x: torch.Tensor, confidence_threshold: Optional[float] = None) -> Dict[str, Any]:
        detections = self.predict_boxes(x, confidence_threshold)
        return {
            "boxes": [d["box"] for d in detections],
            "labels": [d["label"] for d in detections],
            "scores": [d["score"] for d in detections],
        }
