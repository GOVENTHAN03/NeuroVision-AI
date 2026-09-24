"""Milesial U-Net (Pytorch-UNet) model for NeuroVision AI framework.

Wraps the milesial/Pytorch-UNet repository (2D/3D capable U-Net) and
exposes it through the TumorClassifier interface.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, Any, List

from medical_ai.models.classifier_interface import TumorClassifier
from medical_ai.models.registry import register_model


@register_model("milesial_unet")
class MilesialUNetClassifier(TumorClassifier):
    """Milesial Pytorch-UNet-based model for medical image segmentation."""

    def __init__(self):
        self._name = "milesial_unet"
        self._classes = ["background", "liver", "kidney", "spleen", "brain", "bone"]
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_loaded = False
        self.input_resolution = [512, 512]
        self.input_channels = 1

    @property
    def name(self) -> str:
        return self._name

    @property
    def classes(self) -> list[str]:
        return self._classes

    def load_weights(self, path: str = None) -> None:
        """Initialize the Milesial U-Net model.

        Args:
            path: Optional path to a checkpoint (.pth). If omitted, the model is
                  built from the cloned milesial/Pytorch-UNet source.
        """
        try:
            repo_path = os.path.join(os.path.dirname(__file__))
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)

            from unet.unet_model import UNet as _MilesialUNet

            self.model = _MilesialUNet(
                n_channels=self.input_channels,
                n_classes=len(self._classes),
                bilinear=False,
            ).to(self.device)

            if path and os.path.exists(path):
                state = torch.load(path, map_location=self.device)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                self.model.load_state_dict(state, strict=False)
                print(f"[MilesialUNetClassifier] Loaded weights from {path}")

            self.model.eval()
            self.model_loaded = True
            print("[MilesialUNetClassifier] Model initialized.")
        except Exception as e:  # noqa: BLE001
            print(f"[MilesialUNetClassifier] Error loading model: {e}")
            self._initialize_fallback()

    def _initialize_fallback(self) -> None:
        """Simple 2D U-Net fallback if the source import fails."""

        class SimpleUNet(nn.Module):
            def __init__(self, n_channels=1, n_classes=6):
                super().__init__()
                self.enc1 = nn.Sequential(nn.Conv2d(n_channels, 32, 3, padding=1), nn.ReLU())
                self.pool = nn.MaxPool2d(2)
                self.enc2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
                self.up = nn.ConvTranspose2d(64, 32, 2, stride=2)
                self.dec = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
                self.out = nn.Conv2d(32, n_classes, 1)

            def forward(self, x):
                x = self.pool(self.enc1(x))
                x = self.enc2(x)
                x = self.up(x)
                x = self.dec(x)
                return self.out(x)

        self.model = SimpleUNet(self.input_channels, len(self._classes)).to(self.device)
        self.model.eval()
        self.model_loaded = True
        print("[MilesialUNetClassifier] Using fallback U-Net.")

    def predict(self, image: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_weights() first.")

        data = image.astype(np.float32)
        if data.max() > 1.0:
            data = data / 255.0
        if data.ndim == 3:
            data = data[0]
        if data.ndim == 2:
            data = data[np.newaxis, ...]
        if data.ndim == 3 and data.shape[0] not in (1, 3):
            data = data[0:1]

        tensor = torch.from_numpy(data).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(tensor)
            probs = torch.softmax(out, dim=1)
            if probs.ndim == 4:
                probs = probs.mean(dim=(2, 3))
            top_conf, top_idx = torch.max(probs, dim=1)

        confidence = float(top_conf.item())
        prediction = self.classes[top_idx.item()]
        probs_dict = {cls: float(p) for cls, p in zip(self.classes, probs.squeeze().tolist())}
        return prediction, confidence, probs_dict

    def get_gradcam_target_layer(self) -> Any:
        return None
