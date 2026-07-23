"""
Unified Object Detector Class implementing BaseObjectDetector interface.
Wraps RT-DETR, YOLOv11, GroundingDINO, and DETR for medical lesion & abnormality detection.
"""

from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import logging

from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.detection.object_detector import MedicalObjectDetector

logger = logging.getLogger(__name__)


class UnifiedDetector(BaseObjectDetector):
    """
    Unified medical object detection engine enforcing BaseObjectDetector interface.
    """

    def __init__(
        self,
        backbone_type: str = "rt_detr",
        num_classes: int = 8,
        confidence_threshold: float = 0.25
    ):
        super().__init__()
        self.detector = MedicalObjectDetector(
            backbone_type=backbone_type,
            num_classes=num_classes,
            confidence_threshold=confidence_threshold
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return self.detector(x)

    def predict_boxes(self, x: torch.Tensor, confidence_threshold: float = 0.25) -> List[Dict[str, Any]]:
        return self.detector.predict_boxes(x, confidence_threshold=confidence_threshold)
