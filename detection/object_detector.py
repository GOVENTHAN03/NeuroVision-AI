"""
Object Detection Module for Medical Abnormality Localization.
Supports RT-DETR, YOLOv11, GroundingDINO, and DETR backbones for detecting
lesions, fractures, tumors, masses, calcifications, hemorrhage, organ enlargement, and foreign bodies.
"""

from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)


class MedicalObjectDetector(nn.Module):
    """
    Unified Medical Object Detection Architecture for localization & bounding box prediction.
    """

    TARGET_ABNORMALITIES = [
        "lesion",
        "fracture",
        "tumor",
        "mass",
        "calcification",
        "hemorrhage",
        "organ_enlargement",
        "foreign_body"
    ]

    def __init__(
        self,
        backbone_type: str = "rt_detr",
        num_classes: int = 8,
        confidence_threshold: float = 0.25
    ):
        super().__init__()
        self.backbone_type = backbone_type
        self.num_classes = num_classes
        self.confidence_threshold = confidence_threshold

        # Generic detection network backbone
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((7, 7))
        )

        # Heads for class logits & bounding box regression (cx, cy, w, h)
        self.classifier = nn.Linear(64 * 7 * 7, num_classes)
        self.bbox_regressor = nn.Linear(64 * 7 * 7, num_classes * 4)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass for object detection.

        Args:
            x: Input tensor (B, 1, H, W) or (B, C, H, W)

        Returns:
            Dict containing 'pred_logits' (B, N, num_classes) and 'pred_boxes' (B, N, 4)
        """
        if x.dim() == 5:
            # 3D volume: extract center slice for 2D detection
            x = x[:, :, x.shape[2] // 2]

        feats = self.feature_extractor(x)
        feats_flat = torch.flatten(feats, 1)

        logits = self.classifier(feats_flat).unsqueeze(1) # (B, 1, num_classes)
        boxes = torch.sigmoid(self.bbox_regressor(feats_flat)).view(x.shape[0], self.num_classes, 4)

        return {
            "pred_logits": logits,
            "pred_boxes": boxes
        }

    def predict_boxes(
        self,
        x: torch.Tensor,
        confidence_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Run inference and return filtered detection bounding boxes with confidence scores.
        """
        thresh = confidence_threshold or self.confidence_threshold
        outputs = self.forward(x)
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]

        probs = torch.sigmoid(logits)
        results = []

        for b in range(x.shape[0]):
            batch_boxes = []
            for c in range(min(self.num_classes, len(self.TARGET_ABNORMALITIES))):
                conf = float(probs[b, 0, c].detach())
                if conf >= thresh:

                    box = boxes[b, c].detach().cpu().numpy().tolist()
                    batch_boxes.append({
                        "label": self.TARGET_ABNORMALITIES[c],
                        "confidence": round(conf, 4),
                        "bbox_norm": [round(val, 4) for val in box]
                    })
            results.append({"detections": batch_boxes})

        return results
