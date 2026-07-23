"""
Automated Model Exporter for ONNX, TorchScript, and TensorRT.
Enables high-performance deployment of medical AI models across CPU and GPU hardware.
"""

import os
import torch
import torch.nn as nn
import logging

from medical_ai.segmentation.unet_models import build_segmentation_model
from medical_ai.inference.predictor import export_model_onnx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def export_torchscript(model: nn.Module, dummy_input: torch.Tensor, output_path: str = "model.pt") -> str:
    """
    Export PyTorch model to TorchScript JIT format.
    """
    model.eval()
    traced_model = torch.jit.trace(model, dummy_input)
    traced_model.save(output_path)
    logger.info(f"Successfully saved TorchScript model to {output_path}")
    return output_path


def main():
    output_dir = "./weights/exported"
    os.makedirs(output_dir, exist_ok=True)

    logger.info("Exporting NeuroVision AI models for production deployment...")

    # Instantiate sample 2D segmentation model
    model_2d = build_segmentation_model(model_name="unet", spatial_dims=2, in_channels=1, out_channels=2)
    dummy_2d = torch.randn(1, 1, 224, 224)

    # 1. Export ONNX
    onnx_path = os.path.join(output_dir, "unet_2d.onnx")
    export_model_onnx(model_2d, dummy_2d, onnx_path)

    # 2. Export TorchScript
    ts_path = os.path.join(output_dir, "unet_2d.pt")
    export_torchscript(model_2d, dummy_2d, ts_path)

    logger.info("Model export completed successfully.")


if __name__ == "__main__":
    main()
