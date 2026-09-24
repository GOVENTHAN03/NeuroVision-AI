"""ResNet50 model for NeuroVision AI framework."""

import os
import torch
import torch.nn as nn
from typing import Tuple, Dict, Any
from PIL import Image

from medical_ai.models.classifier_interface import TumorClassifier
from medical_ai.models.registry import register_model


@register_model("resnet50")
class ResNet50Classifier(TumorClassifier):
    """ResNet50 classifier for tumor detection in medical images."""
    
    def __init__(self):
        self._name = "resnet50"
        self._classes = ["glioma", "meningioma", "pituitary", "normal"]
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    @property
    def name(self) -> str:
        return self._name
    
    @property
    def classes(self) -> list[str]:
        return self._classes
    
    def load_weights(self, path: str) -> None:
        """Load ResNet50 weights."""
        import torch
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model weights not found at {path}")
        
        self.model = torch.hub.load('pytorch/vision:v0.10.0', 'resnet50', pretrained=False)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(self._classes))
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        print(f"[ResNet50Classifier] Loaded weights from {path}")
    
    def predict(self, image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Run prediction on a preprocessed image."""
        if self.model is None:
            raise RuntimeError("Model weights not loaded. Call load_weights() first.")
        
        # Preprocess image
        if isinstance(image, np.ndarray):
            if image.ndim == 3 and image.shape[0] in (1, 3):
                image = np.transpose(image, (1, 2, 0))
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            pil_img = Image.fromarray(image).convert("RGB")
        else:
            pil_img = image.convert("RGB")
        
        # Transform
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize((224, 224)),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        
        img_tensor = transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
        
        # Build probability dict
        probs = {cls_name: float(prob) for cls_name, prob in zip(self.classes, probabilities)}
        
        # Get top prediction
        top_idx = torch.argmax(outputs, dim=1).item()
        top_class = self.classes[top_idx]
        top_conf = float(probabilities[top_idx])
        
        return top_class, top_conf, probs
    
    def get_gradcam_target_layer(self) -> Any:
        """Return the last conv layer for Grad-CAM."""
        if not self.model:
            return None
        try:
            return self.model.layer4[-1].conv3
        except:
            return None