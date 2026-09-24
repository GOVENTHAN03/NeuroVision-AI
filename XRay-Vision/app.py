"""XRay-Vision: AI-powered chest X-ray analysis application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .xray_vision import process_image
from .model import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="XRay-Vision: Chest X-ray analysis")
    parser.add_argument(
        "--image",
        type=str,
        required=False,
        help="Path to input X-ray image",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=False,
        default="resnet50",
        choices=["resnet50", "chexnet", "efficientnet_b0", "swin_unetr", "ported_kaggle_cnn"],
        help="Model to use for analysis",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=False,
        default="output",
        help="Output directory for results",
    )
    args = parser.parse_args()

    image_path = args.image
    if not image_path:
        print("Error: --image argument is required")
        sys.exit(1)

    model_name = args.model
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = load_model(model_name)
    process_image(image_path, model, output_dir)


if __name__ == "__main__":
    main()