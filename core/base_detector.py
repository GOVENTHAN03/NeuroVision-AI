"""
Abstract Base Interface for Medical Object Detection Models.
Enforces a uniform contract for RT-DETR, YOLOv11, GroundingDINO, and DETR.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn


class BaseObjectDetector(nn.Module, ABC):
    """
    Abstract interface for medical abnormality detection networks.
    """

    @abstractmethod
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass returning raw bounding box and classification prediction dict.
        """
        pass

    @abstractmethod
    def predict_boxes(self, x: torch.Tensor, confidence_threshold: float = 0.25) -> List[Dict[str, Any]]:
        """
        Run object detection inference and return bounding boxes with class labels and confidence.
        """
        pass
