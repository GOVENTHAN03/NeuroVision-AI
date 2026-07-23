from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

class DiseaseRegistry:
    """
    Central registry mapping prediction indices to specific diseases.
    Allows dynamic registration of new diseases without modifying core architectures.
    """
    
    _registry: Dict[str, List[str]] = {
        "chestxray14": [
            "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
            "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema",
            "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"
        ],
        "chexpert": [
            "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
            "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
            "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other",
            "Fracture", "Support Devices"
        ],
        "rsna_pneumonia": [
            "Pneumonia"
        ],
        "brain_tumor_mri": [
            "Glioma", "Meningioma", "Pituitary Tumor"
        ]
    }

    @classmethod
    def register_disease_module(cls, module_name: str, diseases: List[str]) -> None:
        """
        Register a new disease module (dataset).
        
        Args:
            module_name: Unique identifier for the dataset/module.
            diseases: List of disease strings corresponding to the model's output indices.
        """
        if module_name in cls._registry:
            logger.warning(f"Disease module '{module_name}' already exists. Overwriting.")
            
        cls._registry[module_name] = diseases
        logger.info(f"Successfully registered disease module '{module_name}' with {len(diseases)} classes.")

    @classmethod
    def get_diseases(cls, module_name: str) -> List[str]:
        """
        Get the list of diseases for a specific module.
        """
        if module_name not in cls._registry:
            raise KeyError(f"Disease module '{module_name}' not found in registry.")
        return cls._registry[module_name]

    @classmethod
    def get_num_classes(cls, module_name: str) -> int:
        """
        Get the number of classes for a specific module to automatically configure the classification head.
        """
        return len(cls.get_diseases(module_name))

    @classmethod
    def map_predictions(
        cls, 
        module_name: str, 
        probabilities: List[float], 
        threshold: float = 0.5
    ) -> Dict[str, Dict[str, float]]:
        """
        Map raw probability outputs to their corresponding disease labels.
        
        Returns:
            Dictionary containing 'positive_findings' and 'all_findings' with probabilities.
        """
        diseases = cls.get_diseases(module_name)
        
        if len(probabilities) != len(diseases):
            raise ValueError(f"Length of probabilities ({len(probabilities)}) does not match diseases ({len(diseases)}).")
            
        positive_findings = {}
        all_findings = {}
        
        for i, disease in enumerate(diseases):
            prob = float(probabilities[i])
            all_findings[disease] = prob
            if prob >= threshold:
                positive_findings[disease] = prob
                
        return {
            "positive_findings": positive_findings,
            "all_findings": all_findings
        }
