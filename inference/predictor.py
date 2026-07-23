"""
Inference Pipeline and 3D Volume Predictor for NeuroVision AI.
Provides 3D Sliding Window Inference with Gaussian Blending for Large CT/MRI Volumes.
"""

from typing import Tuple, Union, Optional, Dict, Any
import numpy as np
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

try:
    from monai.inferers import sliding_window_inference
    MONAI_INFERER_AVAILABLE = True
except ImportError:
    MONAI_INFERER_AVAILABLE = False


class SlidingWindowPredictor:
    """
    Predictor for 3D Medical Volumes using overlapping patch sliding windows.
    Eliminates boundary artifacts in large volumetric CT and MRI scans.
    """

    def __init__(
        self,
        model: nn.Module,
        roi_size: Tuple[int, int, int] = (96, 96, 96),
        sw_batch_size: int = 4,
        overlap: float = 0.5,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.roi_size = roi_size
        self.sw_batch_size = sw_batch_size
        self.overlap = overlap
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_volume(self, volume_tensor: torch.Tensor) -> torch.Tensor:
        """
        Run 3D sliding window inference on a full 3D volume tensor (C, D, H, W) or (B, C, D, H, W).

        Returns:
            Probability volume tensor.
        """
        if volume_tensor.ndim == 4:
            volume_tensor = volume_tensor.unsqueeze(0) # Add batch dim (1, C, D, H, W)

        volume_tensor = volume_tensor.to(self.device)

        if MONAI_INFERER_AVAILABLE:
            outputs = sliding_window_inference(
                inputs=volume_tensor,
                roi_size=self.roi_size,
                sw_batch_size=self.sw_batch_size,
                predictor=self.model,
                overlap=self.overlap,
                mode="gaussian"
            )
        else:
            # Fallback direct pass or 2D slice inference if roi is larger than volume
            logger.info("Running standard forward pass (MONAI inferer unavailable)")
            outputs = self.model(volume_tensor)

        return outputs


def export_model_onnx(
    model: nn.Module,
    dummy_input: torch.Tensor,
    output_path: str = "model.onnx"
) -> str:
    """
    Export PyTorch medical AI model to ONNX runtime format.
    """
    model.eval()
    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}}
    )
    logger.info(f"Successfully exported model to ONNX format: {output_path}")
    return output_path
