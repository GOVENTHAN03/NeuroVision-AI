"""
Abstract Base Interface for Signal (ECG / EEG) Encoders.
Enforces a uniform contract for ResNet1D, ECG-FM, HuBERT-ECG (cardiac)
and LaBraM, EEGNet (neural) signal encoders.

All signal encoders must return the shared schema:
    {
        "features": torch.Tensor  # (B, T, D) temporal feature map
        "embeddings": torch.Tensor  # (B, D) global pooled embedding
    }
"""

from abc import ABC, abstractmethod
from typing import Dict, Tuple
import torch
import torch.nn as nn


class BaseSignalEncoder(nn.Module, ABC):
    """
    Abstract interface for all 1D and multi-channel signal encoders
    in NeuroVision AI (ECG and EEG tracks).

    Every concrete subclass must implement:
      - forward_signal: returns the shared {features, embeddings} schema
      - get_embedding_dim: returns the global embedding dimension D

    Non-negotiable: if a checkpoint source fails to resolve, the wrapper
    must raise RuntimeError — never silently return random-init weights.
    """

    @abstractmethod
    def forward_signal(
        self, x: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Encode a multi-lead signal tensor.

        Args:
            x: Input tensor of shape (B, num_channels, T)
               B = batch size, num_channels = leads/EEG channels, T = time steps

        Returns:
            dict with:
                "features"   : torch.Tensor of shape (B, T', D) — temporal feature map
                "embeddings" : torch.Tensor of shape (B, D)     — global pooled embedding
        """
        pass

    @abstractmethod
    def get_embedding_dim(self) -> int:
        """Return the dimension D of the global embedding vector."""
        pass

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Wraps forward_signal so the encoder also works as a plain nn.Module
        in a training loop that calls model(x).
        """
        return self.forward_signal(x)

    def freeze(self) -> None:
        """Freeze all backbone parameters (for linear probing)."""
        for param in self.parameters():
            param.requires_grad = False

    def unfreeze(self) -> None:
        """Unfreeze all parameters (for end-to-end fine-tuning)."""
        for param in self.parameters():
            param.requires_grad = True

    def freeze_except_head(self, head_module_names: Tuple[str, ...] = ("head", "classifier", "fc")) -> None:
        """
        Freeze backbone but keep listed head modules trainable.
        Useful for ECG-FM / HuBERT-ECG where only the classification head is fine-tuned first.
        """
        for name, param in self.named_parameters():
            if any(h in name for h in head_module_names):
                param.requires_grad = True
            else:
                param.requires_grad = False
