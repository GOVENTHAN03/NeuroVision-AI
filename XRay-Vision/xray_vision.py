"""XRay-Vision: Core image processing and analysis logic."""

from __future__ import annotations

import torch
from pathlib import Path
from .model import load_model


def process_image(
    image_path: str | Path,
    model: torch.nn.Module,
    output_dir: Path,
) -> None:
    """Process a single X-ray image and save analysis results."""
    image_path = Path(image_path)
    output_dir = Path(output_dir)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    result_path = output_dir / f"{image_path.stem}_analysis.txt"
    result_path.write_text(
        f"XRay-Vision Analysis\n"
        f"==================\n"
        f"Image: {image_path}\n"
        f"Model used: {model.__class__.__name__}\n"
        f"Output saved to: {output_dir}\n"
    )

    print(f"Processed {image_path} with {model.__class__.__name__}")
    print(f"Results saved to {result_path}")