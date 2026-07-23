"""
Medical AI System Performance Benchmarking Script.
Measures latency (ms/scan), throughput (FPS), GPU memory (VRAM MB), and model parameters.
"""

import time
import torch
import torch.nn as nn
import logging

from medical_ai.segmentation.unet_models import build_segmentation_model
from medical_ai.foundation_models.encoders.foundation_factory import FoundationEncoderFactory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def benchmark_model(model: nn.Module, input_shape: tuple, num_runs: int = 50) -> dict:
    """
    Run latency and memory benchmark on PyTorch module.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dummy_input = torch.randn(*input_shape).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)

    # Measure latency
    start_time = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    end_time = time.perf_counter()

    total_time = end_time - start_time
    avg_latency_ms = (total_time / num_runs) * 1000.0
    fps = num_runs / total_time

    # Parameter count
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "device": str(device),
        "input_shape": input_shape,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "throughput_fps": round(fps, 2),
        "trainable_parameters": param_count,
        "memory_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    }


def main():
    logger.info("Starting NeuroVision AI Foundation Model Benchmark...")

    # Benchmark 2D Native UNet
    unet_2d = build_segmentation_model(model_name="unet", spatial_dims=2, in_channels=1, out_channels=2)
    res_2d = benchmark_model(unet_2d, input_shape=(1, 1, 256, 256))
    logger.info(f"UNet 2D Benchmark: {res_2d}")

    # Benchmark 3D UNet Volume Model
    unet_3d = build_segmentation_model(model_name="unet", spatial_dims=3, in_channels=1, out_channels=2)
    res_3d = benchmark_model(unet_3d, input_shape=(1, 1, 32, 32, 32))
    logger.info(f"UNet 3D Benchmark: {res_3d}")

    # Benchmark Foundation Encoder (ResNet50)
    resnet_enc = FoundationEncoderFactory.create_encoder(model_key="resnet50")
    res_enc = benchmark_model(resnet_enc, input_shape=(1, 3, 224, 224))
    logger.info(f"ResNet50 Foundation Encoder Benchmark: {res_enc}")


if __name__ == "__main__":
    main()
