"""
Unified Foundation Encoder Factory.
Supports RAD-DINO, BiomedCLIP, DINOv2, ConvNeXt, EfficientNetV2, DenseNet121, ResNet50, Swin Transformer, and ViT.
Configurable dynamically via Hydra YAML files.

Non-negotiable: if a checkpoint source fails to resolve, this factory raises —
it NEVER silently falls back to random-init weights while still reporting the
configured model name. A "RAD-DINO encoder" with random-init is a correctness bug.
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import logging

from medical_ai.foundation_models.encoders.hf_encoder import HuggingFaceEncoder
from medical_ai.foundation_models.encoders.timm_encoder import TimmEncoder

logger = logging.getLogger(__name__)

# HuggingFace-sourced encoders — must load from HF hub, never fall back to random init
_HF_ENCODER_MAP = {
    "rad_dino": "microsoft/rad-dino",
    "biomedclip": "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224",
    "dinov2": "facebook/dinov2-base",
}

# TIMM-sourced encoders
_TIMM_ENCODER_MAP = {
    "vit": "vit_base_patch16_224",
    "convnext": "convnext_base",
    "efficientnet": "efficientnet_b4",
    "efficientnetv2": "efficientnetv2_m",
    "densenet121": "densenet121",
    "resnet50": "resnet50",
    "swin": "swin_base_patch4_window7_224",
    "swin_transformer": "swin_base_patch4_window7_224",
}


class FoundationEncoderFactory:
    """
    Factory for instantiating medical foundation encoders and vision backbones.
    Source routing is explicit — HF models load from HF, TIMM models load from TIMM.
    """

    SUPPORTED_ENCODERS = {**_HF_ENCODER_MAP, **_TIMM_ENCODER_MAP}

    @classmethod
    def create_encoder(
        cls,
        model_key: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 3,
        source: Optional[str] = None,
        **kwargs,
    ) -> nn.Module:
        """
        Create foundation encoder module.

        Args:
            model_key: Key name or model identifier (e.g. 'rad_dino', 'resnet50', 'dinov2')
            pretrained: Whether to load pre-trained weights. If False, note that for
                        HF models this uses from_config (random init).
            in_channels: Number of input channels (1 for grayscale, 3 for RGB)
            source: "huggingface" | "timm" | None (auto-detect from model_key)

        Raises:
            RuntimeError: If the checkpoint source fails. Never silently falls back.
        """
        key_lower = model_key.lower()

        # Determine source
        if source is None:
            if key_lower in _HF_ENCODER_MAP or "/" in model_key:
                source = "huggingface"
            else:
                source = "timm"

        if source == "huggingface":
            hf_path = _HF_ENCODER_MAP.get(key_lower, model_key)
            try:
                encoder = HuggingFaceEncoder(
                    model_name_or_path=hf_path,
                    pretrained=pretrained,
                    in_channels=in_channels,
                    **kwargs,
                )
                logger.info(f"FoundationEncoderFactory: loaded HF encoder '{hf_path}'")
                return encoder
            except Exception as e:
                raise RuntimeError(
                    f"FoundationEncoderFactory: failed to load HuggingFace encoder '{hf_path}'.\n"
                    f"Error: {e}\n"
                    f"Refusing to fall back to TIMM with random-init weights under the name '{model_key}'.\n"
                    f"Fix the HuggingFace load error or switch source to 'timm' explicitly."
                ) from e

        # TIMM path
        timm_name = _TIMM_ENCODER_MAP.get(key_lower, model_key)
        try:
            encoder = TimmEncoder(
                model_name=timm_name,
                pretrained=pretrained,
                in_channels=in_channels,
                **kwargs,
            )
            logger.info(f"FoundationEncoderFactory: loaded TIMM encoder '{timm_name}'")
            return encoder
        except Exception as e:
            raise RuntimeError(
                f"FoundationEncoderFactory: failed to load TIMM encoder '{timm_name}'.\n"
                f"Error: {e}\n"
                f"Refusing to return an untrained model under the name '{model_key}'."
            ) from e

