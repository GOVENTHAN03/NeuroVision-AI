"""
Datasets module for medical_ai.
"""

from medical_ai.datasets.medical_image_dataset import MedicalImageDataset
from medical_ai.datasets.synthetic_dataset import SyntheticMedicalDataset

__all__ = ["MedicalImageDataset", "SyntheticMedicalDataset"]
