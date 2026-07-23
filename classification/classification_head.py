from typing import Optional
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class ClassificationHead(nn.Module):
    """
    Task-specific Classification Head for Medical Foundation Models.
    Takes embeddings from the foundation encoder and outputs disease predictions.
    Supports Multi-class, Multi-label, and Binary classification.
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        pool_type: str = "avg",
        dropout_rate: float = 0.2,
        task_type: str = "multi-label" # "multi-label", "multi-class", "binary"
    ):
        """
        Args:
            in_features: Dimension of the incoming embedding vector.
            num_classes: Number of diseases/abnormalities to predict.
            pool_type: 'avg' or 'max' pooling if the input is a spatial feature map.
            dropout_rate: Dropout probability for regularization.
            task_type: Defines the final activation.
        """
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.task_type = task_type
        
        logger.info(f"Initializing ClassificationHead: classes={num_classes}, task={task_type}")

        # Spatial Pooling (in case the encoder returns a feature map instead of a pooled vector)
        if pool_type == "avg":
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
        elif pool_type == "max":
            self.pool = nn.AdaptiveMaxPool2d((1, 1))
        else:
            self.pool = nn.Identity()

        # Classification Layers
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input embeddings or feature maps. Shape (B, C, H, W) or (B, C)
            return_logits: If True, returns raw logits. If False, applies Sigmoid/Softmax.
            
        Returns:
            Logits or probabilities.
        """
        # Apply spatial pooling if it's a 4D feature map (B, C, H, W)
        if x.dim() == 4:
            x = self.pool(x)
            x = torch.flatten(x, 1) # Flatten to (B, C)

        # Apply dropout and linear layer
        x = self.dropout(x)
        logits = self.fc(x)

        if return_logits:
            return logits

        # Apply appropriate activation based on the task
        if self.task_type == "multi-label" or self.task_type == "binary":
            return torch.sigmoid(logits)
        elif self.task_type == "multi-class":
            return torch.softmax(logits, dim=1)
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")
