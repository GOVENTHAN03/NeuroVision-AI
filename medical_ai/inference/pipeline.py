"""
AI Inference Pipeline Orchestrator.
Loads the correct model from the registry, preprocesses the image, runs inference, and returns the result.
"""

import os
import time
from typing import Dict, Any

from medical_ai.models.registry import get_model_class
# In a real app we'd load thresholds from medical_ai/config/confidence_thresholds.yaml
CONFIDENCE_HIGH = 0.95
CONFIDENCE_MEDIUM = 0.80
CONFIDENCE_LOW = 0.70

def get_confidence_tier(score: float) -> str:
    if score >= CONFIDENCE_HIGH: return "high"
    elif score >= CONFIDENCE_MEDIUM: return "medium"
    elif score >= CONFIDENCE_LOW: return "low"
    else: return "inconclusive"

def run_pipeline(image_path: str, model_name: str, weights_path: str) -> Dict[str, Any]:
    """
    1. Load image (DICOM/PNG/JPG)
    2. Preprocess (resize, normalize)
    3. Load Model
    4. Predict
    5. Return structured result
    """
    start_time = time.time()
    
    # 1. Load Model
    ModelClass = get_model_class(model_name)
    model = ModelClass()
    model.load_weights(weights_path)
    
    # 2. Preprocess (mocked for scaffolding)
    # In reality: image = preprocess_image(image_path, target_size=model.input_size)
    import numpy as np
    dummy_image = np.zeros((1, 224, 224, 3))
    
    # 3. Predict
    predicted_class, top_conf, probs = model.predict(dummy_image)
    
    # 4. Tiering
    tier = get_confidence_tier(top_conf)
    
    inference_time = (time.time() - start_time) * 1000
    
    return {
        "model_name": model.name,
        "predicted_class": predicted_class,
        "confidence_score": top_conf,
        "confidence_tier": tier,
        "raw_probabilities": probs,
        "inference_time_ms": inference_time,
        "gradcam_path": None # Handled separately
    }
