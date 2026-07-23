"""
Classification module for medical_ai.
"""

from medical_ai.classification.classification_head import ClassificationHead
from medical_ai.classification.disease_registry import DiseaseRegistry
from medical_ai.classification.ensemble_classifier import EnsembleClassifier

__all__ = ["ClassificationHead", "DiseaseRegistry", "EnsembleClassifier"]
