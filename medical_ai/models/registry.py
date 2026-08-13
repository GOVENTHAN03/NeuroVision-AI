"""
Model Registry.
Maps model configuration strings (e.g. 'efficientnet_b0') to their respective class definitions.
"""

from typing import Dict, Type
from medical_ai.models.classifier_interface import TumorClassifier

_MODEL_REGISTRY: Dict[str, Type[TumorClassifier]] = {}

def register_model(name: str):
    """Decorator to register a model class in the central registry."""
    def wrapper(cls: Type[TumorClassifier]):
        _MODEL_REGISTRY[name] = cls
        return cls
    return wrapper

def get_model_class(name: str) -> Type[TumorClassifier]:
    """Retrieve a model class by name."""
    if name not in _MODEL_REGISTRY:
        available = list(_MODEL_REGISTRY.keys())
        raise ValueError(f"Model '{name}' not found in registry. Available models: {available}")
    return _MODEL_REGISTRY[name]

def list_available_models() -> list[str]:
    """List all registered models."""
    return list(_MODEL_REGISTRY.keys())
