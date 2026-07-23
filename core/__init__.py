"""
Core abstract interfaces and base modules for medical_ai.
"""

from medical_ai.core.base_model import BaseMedicalModel
from medical_ai.core.base_encoder import BaseFoundationEncoder
from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.core.base_classifier import BaseClassifier
from medical_ai.core.base_signal_encoder import BaseSignalEncoder

__all__ = [
    "BaseMedicalModel",
    "BaseFoundationEncoder",
    "BaseSegmentationModel",
    "BaseObjectDetector",
    "BaseClassifier",
    "BaseSignalEncoder",
]
