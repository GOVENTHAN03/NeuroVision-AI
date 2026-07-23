"""
Spatial & Multimodal Feature Extractor for Medical AI Foundation Models.
Combines Transformer CLS token embeddings, CNN spatial feature maps, and Radiomic statistics.
"""

from typing import Dict, Any, Union, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np
import logging

from medical_ai.radiomics.radiomics_extractor import RadiomicsExtractor

logger = logging.getLogger(__name__)


class MultimodalSpatialFeatureExtractor(nn.Module):
    """
    Extracts unified feature embedding vectors combining deep neural features & radiomics.
    """

    def __init__(self, cnn_out_dim: int = 512, transformer_out_dim: int = 768):
        super().__init__()
        self.radiomics_extractor = RadiomicsExtractor()
        self.projection = nn.Linear(cnn_out_dim + transformer_out_dim, 512)

    def extract_deep_features(self, cnn_feats: torch.Tensor, trans_feats: torch.Tensor) -> torch.Tensor:
        """
        Concatenate and project spatial CNN and Transformer embeddings.
        """
        if cnn_feats.dim() > 2:
            cnn_feats = torch.mean(cnn_feats, dim=tuple(range(2, cnn_feats.dim())))

        if trans_feats.dim() > 2:
            trans_feats = trans_feats[:, 0] # CLS token

        concat_feats = torch.cat([cnn_feats, trans_feats], dim=1)
        return self.projection(concat_feats)

    def extract_combined_features(
        self,
        image_np: np.ndarray,
        mask_np: Optional[np.ndarray],
        deep_embedding: torch.Tensor
    ) -> Dict[str, Any]:
        """
        Combine deep model embeddings with extracted radiomic shape and texture features.
        """
        rad_features = self.radiomics_extractor.extract_features(image_np, mask_np)
        deep_vector = deep_embedding.detach().cpu().numpy().squeeze().tolist()

        return {
            "deep_embedding_dim": len(deep_vector) if isinstance(deep_vector, list) else 1,
            "radiomics_feature_count": len(rad_features),
            "radiomics": rad_features,
            "deep_embedding_sample": deep_vector[:8] if isinstance(deep_vector, list) else []
        }
