"""
Abstract interface for all Tumor Classifiers in NeuroVision AI.
Enforces a standard contract so the pipeline can swap models easily.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple
import numpy as np


class TumorClassifier(ABC):
    """
    Base class that all models must implement.
    Allows the inference pipeline to treat all models uniformly.
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model's identifier string (e.g. 'efficientnet_b0')."""
        pass

    @property
    @abstractmethod
    def classes(self) -> list[str]:
        """Return the list of class labels in order."""
        pass

    @abstractmethod
    def load_weights(self, path: str) -> None:
        """Load pretrained weights from the specified path."""
        pass

    @abstractmethod
    def predict(self, image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """
        Run inference on a single preprocessed image.
        
        Args:
            image: Preprocessed numpy array/tensor.
            
        Returns:
            Tuple containing:
            - predicted_class: str
            - top_confidence: float
            - raw_probabilities: dict mapping class name to probability
        """
        pass

    @abstractmethod
    def get_gradcam_target_layer(self) -> Any:
        """
        Return the final convolutional layer to be used for Grad-CAM.
        If the model does not support Grad-CAM, return None.
        """
        pass
