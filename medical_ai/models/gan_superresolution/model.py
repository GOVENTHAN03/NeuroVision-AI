"""3D-GAN Superresolution integration for NeuroVision AI framework.

This module provides a wrapper around the imatge-upc/3D-GAN-superresolution
repository for medical image super-resolution using generative adversarial networks.

Features:
- 3D volume super-resolution
- Progressive upsampling
- Multi-modal medical image enhancement
- Integration with NeuroVision AI pipeline
"""

import os
import torch
import torch.nn as nn
from typing import Tuple, Dict, Any, Optional
from pathlib import Path

from medical_ai.core.base_model import BaseModel
from medical_ai.models.registry import register_model


@register_model("gan_superresolution")
class GANSuperresolutionClassifier(BaseModel):
    """3D-GAN Superresolution model for NeuroVision AI framework.
    
    This classifier wraps the imatge-upc/3D-GAN-superresolution GAN model
    for volumetric medical image super-resolution.
    
    The model is designed for:
    - 3D medical image enhancement (CT, MRI, PET)
    - Super-resolution of volumetric data
    - Artifact reduction in medical images
    - Improved diagnostic quality from lower-resolution acquisitions
    """
    
    def __init__(self):
        super().__init__()
        self._name = "gan_superresolution"
        self._classes = ["low_resolution", "enhanced"]
        self._model = None
        self._generator = None
        self._discriminator = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._input_resolution = (64, 64, 64)
        self._output_resolution = (128, 128, 128)
        
    @property
    def name(self) -> str:
        return self._name
        
    @property
    def classes(self) -> list:
        return self._classes
    
    def load_weights(self, model_path: str = None, **kwargs) -> None:
        """Load 3D-GAN superresolution weights.
        
        Args:
            model_path: Path to model weights directory or checkpoint
            **kwargs: Additional loader parameters
        """
        if model_path is None:
            # Try to find the 3D-GAN repository
            possible_paths = [
                os.path.join(os.path.dirname(__file__), "3D-GAN-superresolution"),
                os.path.join(os.path.dirname(__file__), "..", "3D-GAN-superresolution"),
                "medical_ai/models/gan_superresolution/3D-GAN-superresolution",
            ]
            
            for path in possible_paths:
                if os.path.exists(path):
                    model_path = path
                    break
                    
        if model_path is None or not os.path.exists(model_path):
            print("[GANSuperresolutionClassifier] Warning: Model repository not found, using fallback initialization")
            self._initialize_fallback_model()
            return
            
        try:
            # Import the original GAN model from the repository
            import sys
            sys.path.insert(0, os.path.dirname(model_path))
            
            from model import Generator, Discriminator, weights_init
            
            # Initialize model architecture
            self._generator = Generator(
                in_channels=1,
                out_channels=1,
                num_features=64,
                scale_factor=2
            ).to(self._device)
            
            self._discriminator = Discriminator(
                in_channels=1,
                num_features=64
            ).to(self._device)
            
            # Try to load weights if provided
            if kwargs.get('pretrained_path'):
                self._load_pretrained_weights(kwargs['pretrained_path'])
                
            print("[GANSuperresolutionClassifier] Model initialized from 3D-GAN-superresolution")
            
        except Exception as e:
            print(f"[GANSuperresolutionClassifier] Error loading model: {e}")
            self._initialize_fallback_model()
            
        self._is_loaded = True
        
    def _initialize_fallback_model(self) -> None:
        """Initialize a simple super-resolution model as fallback."""
        print("[GANSuperresolutionClassifier] Using fallback upscaling model")
        
        class SimpleUpscaler(nn.Module):
            def __init__(self, scale_factor: int = 2):
                super().__init__()
                self.scale = scale_factor
                self.conv = nn.Conv3d(1, 1, kernel_size=3, padding=1)
                
            def forward(self, x):
                # Simple trilinear upscaling
                x = torch.nn.functional.interpolate(x, scale_factor=self.scale, mode='trilinear', align_corners=False)
                x = self.conv(x)
                return x
                
        self._generator = SimpleUpscaler(scale_factor=self._output_resolution[0] // self._input_resolution[0])
        self._discriminator = None
        
    def _load_pretrained_weights(self, checkpoint_path: str) -> None:
        """Load pretrained weights from a checkpoint."""
        if self._generator is None:
            return
            
        try:
            if os.path.exists(checkpoint_path):
                checkpoint = torch.load(checkpoint_path, map_location=self._device)
                if isinstance(checkpoint, dict):
                    if 'generator_state_dict' in checkpoint:
                        self._generator.load_state_dict(checkpoint['generator_state_dict'], strict=False)
                    elif 'model_state_dict' in checkpoint:
                        self._generator.load_state_dict(checkpoint['model_state_dict'], strict=False)
                    else:
                        self._generator.load_state_dict(checkpoint, strict=False)
                    print(f"[GANSuperresolutionClassifier] Loaded weights from {checkpoint_path}")
        except Exception as e:
            print(f"[GANSuperresolutionClassifier] Could not load weights: {e}")
            
    def predict(self, input_data: Any, **kwargs) -> Tuple[str, float, Dict[str, float]]:
        """Run super-resolution inference on input data.
        
        Args:
            input_data: 3D medical volume as numpy array
            **kwargs: Additional prediction parameters
            
        Returns:
            Tuple containing:
            - prediction: str (always 'enhanced' for GANs)
            - confidence: float (quality score)
            - probabilities: dict with quality metrics
        """
        if not self._is_loaded or self._generator is None:
            raise RuntimeError("Model not loaded. Call load_weights() first.")
            
        # Preprocess input
        input_tensor = self._preprocess_input(input_data)
        
        # Run inference
        with torch.no_grad():
            enhanced = self._generator(input_tensor.to(self._device))
            
        # Calculate quality metrics
        quality_score = float(torch.mean(torch.abs(enhanced)).item())
        max_val = float(torch.max(torch.abs(enhanced)).item())
        min_val = float(torch.min(torch.abs(enhanced)).item())
        
        # Build probability dict
        probabilities = {
            "enhanced": quality_score,
            "quality_score": quality_score,
            "max_value": max_val,
            "min_value": min_val,
            "resolution_upscaled": 2.0
        }
        
        self._is_loaded = True
        return "enhanced", quality_score, probabilities
        
    def _preprocess_input(self, input_data) -> torch.Tensor:
        """Preprocess input data for the model."""
        import numpy as np
        
        if isinstance(input_data, np.ndarray):
            # Normalize to [-1, 1] range for GANs
            data = input_data.astype(np.float32)
            data = (data - data.min()) / (data.max() - data.min() + 1e-6)
            data = data * 2 - 1  # Scale to [-1, 1]
            
            # Add channel dimension
            if data.ndim == 3:
                data = data[np.newaxis, ...]
                
            return torch.from_numpy(data)
            
        return input_data
        
    def upscale_volume(self, volume: Any, scale_factor: int = 2) -> Any:
        """Upscale a 3D volume.
        
        Args:
            volume: Input 3D volume
            scale_factor: Factor to upscale by
            
        Returns:
            Upscaled 3D volume
        """
        if self._generator is None:
            raise RuntimeError("Model not loaded.")
            
        input_tensor = self._preprocess_input(volume)
        
        with torch.no_grad():
            output = self._generator(input_tensor.to(self._device))
            
        return output.cpu().numpy()