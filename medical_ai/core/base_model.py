"""
Base Model Interface for NeuroVision AI Framework.

This defines the contract that all models must implement to be compatible
with the NeuroVision AI inference pipeline.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Tuple, Optional
import numpy as np


class BaseModel(ABC):
    """
    Abstract base class for all models in NeuroVision AI.
    
    This interface ensures all models implement the required methods
    for consistent interaction with the inference pipeline.
    """
    
    def __init__(self):
        self._is_loaded = False
        self._model_name = self.__class__.__name__
        
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the model identifier string."""
        pass
        
    @property
    @abstractmethod
    def classes(self) -> list:
        """Return the list of class labels."""
        pass
        
    @abstractmethod
    def load_weights(self, model_path: str, **kwargs) -> None:
        """
        Load model weights from the specified path.
        
        Args:
            model_path: Path to model weights or checkpoint
            **kwargs: Additional model-specific parameters
        """
        pass
        
    @abstractmethod
    def predict(self, input_data: np.ndarray, **kwargs) -> Tuple[str, float, Dict[str, float]]:
        """
        Run inference on input data.
        
        Args:
            input_data: Preprocessed input data as numpy array
            **kwargs: Additional prediction parameters
            
        Returns:
            Tuple containing:
            - predicted_class: str
            - confidence: float (0-1)
            - probabilities: dict mapping class names to confidence scores
        """
        pass
        
    @abstractmethod
    def get_gradcam_target_layer(self) -> Any:
        """
        Return the target layer for Grad-CAM visualization.
        
        Returns:
            Layer to use for Grad-CAM computation, or None if not supported
        """
        pass
        
    def is_loaded(self) -> bool:
        """Check if model weights have been loaded."""
        return self._is_loaded
        
    def set_loaded(self, loaded: bool = True) -> None:
        """Set the model loaded state."""
        self._is_loaded = loaded
        
    def preprocess_input(self, input_data: np.ndarray) -> np.ndarray:
        """
        Preprocess input data before prediction.
        Override in subclasses for model-specific preprocessing.
        
        Args:
            input_data: Raw input data
            
        Returns:
            Preprocessed data ready for model input
        """
        return input_data
        
    def postprocess_output(self, raw_output: Any) -> Tuple[str, float, Dict[str, float]]:
        """
        Postprocess raw model output into standard format.
        Override in subclasses for model-specific postprocessing.
        
        Args:
            raw_output: Raw output from model.forward()
            
        Returns:
            Standardized prediction tuple
        """
        # Default implementation - should be overridden by subclasses
        raise NotImplementedError("Subclasses must implement postprocess_output")