"""Ported Kaggle CNN model for NeuroVision AI framework."""

import os
import numpy as np
from typing import Tuple, Dict, Any

from medical_ai.models.classifier_interface import TumorClassifier
from medical_ai.models.registry import register_model


@register_model("ported_kaggle_cnn")
class PortedKaggleCNNClassifier(TumorClassifier):
    """Ported Kaggle CNN model for tumor classification."""
    
    def __init__(self):
        self._name = "ported_kaggle_cnn"
        self._classes = ["glioma", "meningioma", "pituitary", "normal"]
        self.model = None
        
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def classes(self) -> list[str]:
        return self._classes
    
    def load_weights(self, path: str) -> None:
        """Load Kaggle CNN weights."""
        import tensorflow as tf
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model weights not found at {path}")
        self.model = tf.keras.models.load_model(path)
        print(f"[PortedKaggleCNNClassifier] Loaded weights from {path}")
    
    def predict(self, image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Run prediction on a preprocessed image."""
        if self.model is None:
            raise RuntimeError("Model weights not loaded. Call load_weights() first.")
            
        # Ensure image is in batch format (1, H, W, C)
        if len(image.shape) == 3:
            image = np.expand_dims(image, axis=0)
            
        predictions = self.model.predict(image, verbose=0)[0]
        
        # Build probability dict
        probs = {cls_name: float(pred) for cls_name, pred in zip(self.classes, predictions)}
        
        # Get top prediction
        top_idx = np.argmax(predictions)
        top_class = self.classes[top_idx]
        top_conf = float(predictions[top_idx])
        
        return top_class, top_conf, probs
    
    def get_gradcam_target_layer(self) -> Any:
        """Return the last conv layer for Grad-CAM."""
        if not self.model:
            return None
        # Example for ResNet50V2 backend
        try:
            return self.model.get_layer("resnet50v2").get_layer("post_relu")
        except:
            return None