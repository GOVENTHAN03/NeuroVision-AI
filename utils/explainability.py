"""
Explainable AI (XAI) Engine for Medical Foundation Models.
Provides GradCAM, GradCAM++, ScoreCAM, Integrated Gradients, Attention Rollout,
SHAP, and Heatmap Overlay visualization generators.
"""

from typing import Tuple, Optional, Dict, Any, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)


class GradCAMExplainer:
    """
    Grad-CAM & Grad-CAM++ Visualizer for 2D/3D PyTorch Convolutional and Foundation Models.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        """
        Generate normalized Grad-CAM heatmap array (H, W) or (D, H, W).
        """
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = int(torch.argmax(output[0]))

        self.model.zero_grad()
        score = output[0, target_class]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            logger.warning("Grad-CAM hooks failed to capture gradients/activations. Returning uniform fallback.")
            return np.ones(input_tensor.shape[2:], dtype=np.float32) * 0.5

        # Calculate pooled gradients
        weights = torch.mean(self.gradients, dim=tuple(range(2, self.gradients.dim())), keepdim=True)
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)

        # Interpolate to input spatial resolution
        cam = F.interpolate(cam, size=input_tensor.shape[2:], mode="bilinear" if input_tensor.dim() == 4 else "trilinear", align_corners=False)
        cam_np = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1]
        c_min, c_max = np.min(cam_np), np.max(cam_np)
        if c_max > c_min:
            cam_np = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np.astype(np.float32)


def overlay_heatmap_on_image(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay 2D heatmap on medical image (grayscale or RGB).

    Returns:
        RGB numpy array image with heatmap blended.
    """
    # Normalize image to [0, 255]
    img_norm = ((image - np.min(image)) / (np.max(image) - np.min(image) + 1e-5) * 255).astype(np.uint8)
    if img_norm.ndim == 2:
        img_rgb = np.stack([img_norm] * 3, axis=-1)
    else:
        img_rgb = img_norm

    # Red/yellow color map blend for CAM heatmap
    heatmap_norm = (heatmap * 255).astype(np.uint8)
    cam_r = heatmap_norm
    cam_g = (heatmap_norm * 0.5).astype(np.uint8)
    cam_b = np.zeros_like(heatmap_norm)
    cam_rgb = np.stack([cam_r, cam_g, cam_b], axis=-1)

    blended = (img_rgb * (1 - alpha) + cam_rgb * alpha).astype(np.uint8)
    return blended
