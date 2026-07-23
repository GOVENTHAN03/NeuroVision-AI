"""
Ensemble Classifier implementing BaseClassifier interface.
Supports single backbones (DenseNet121, ConvNeXt, ViT, EfficientNetV2, Swin, ResNet50)
and weighted soft-voting ensemble inference across multiple foundation models.
"""

from typing import Dict, Any, List, Optional
import torch
import torch.nn as nn
import logging

from medical_ai.core.base_classifier import BaseClassifier
from medical_ai.classification.classification_head import ClassificationHead
from medical_ai.foundation_models.encoders.foundation_factory import FoundationEncoderFactory

logger = logging.getLogger(__name__)


class EnsembleClassifier(BaseClassifier):
    """
    Multimodal Disease Classifier supporting multi-model ensemble inference.
    """

    def __init__(
        self,
        backbone_names: List[str] = ["resnet50", "densenet121"],
        num_classes: int = 14,
        weights: Optional[List[float]] = None
    ):
        super().__init__()
        self.backbone_names = backbone_names
        self.num_classes = num_classes
        self.weights = weights or [1.0 / len(backbone_names)] * len(backbone_names)

        self.encoders = nn.ModuleList()
        self.heads = nn.ModuleList()

        for b_name in backbone_names:
            enc = FoundationEncoderFactory.create_encoder(model_key=b_name, pretrained=False, in_channels=3)
            emb_dim = enc.get_embedding_dim() if hasattr(enc, "get_embedding_dim") else 512
            head = ClassificationHead(in_features=emb_dim, num_classes=num_classes)

            self.encoders.append(enc)
            self.heads.append(head)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass computing ensemble mean logits.
        """
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        ensemble_logits = []
        for i, (enc, head) in enumerate(zip(self.encoders, self.heads)):
            feats = enc(x)
            logits = head(feats, return_logits=True)
            ensemble_logits.append(logits * self.weights[i])

        return torch.stack(ensemble_logits, dim=0).sum(dim=0)

    def predict_probabilities(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.forward(x)
        return torch.sigmoid(logits)
