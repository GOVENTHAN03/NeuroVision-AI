"""
Segmentation module for medical_ai.
"""

from medical_ai.segmentation.unet_models import build_segmentation_model, NativeUNet
from medical_ai.segmentation.segmentation_head import SegmentationHead
from medical_ai.segmentation.sam_adapter import MedSAMAdapter
from medical_ai.segmentation.model_selector import AutoSegmentationSelector

__all__ = [
    "build_segmentation_model",
    "NativeUNet",
    "SegmentationHead",
    "MedSAMAdapter",
    "AutoSegmentationSelector",
]
