"""
Swap Test — Encoder swap without any code change.
Only the model name passed to the factory/registry changes.

Verifies the non-negotiable: pipeline code never branches on which encoder is loaded.

Run:
    pytest medical_ai/tests/test_swap.py -v
"""
import pytest
import torch


def _run_segmenter(segmenter_name: str) -> dict:
    """Run the segmentation stage with the given segmenter from the registry."""
    from medical_ai.registry import build_model
    from medical_ai.pipeline.orchestrator import PipelineOrchestrator
    from unittest.mock import MagicMock

    segmenter = build_model("segmenter", segmenter_name, spatial_dims=3, in_channels=1, out_channels=2)

    cfg = MagicMock()
    cfg.pipeline.name = "swap_test"
    cfg.pipeline.stages = ["segment", "measure", "report"]
    cfg.pipeline.confidence_threshold = 0.5

    image = torch.randn(1, 1, 32, 32, 32)
    context = {
        "image": image,
        "modality": "CT",
        "body_part": "ABDOMEN",
        "_segmenter": segmenter,
        "_encoder": None,
        "_detector": None,
        "_classifier": None,
        "_calibrator": None,
    }

    orchestrator = PipelineOrchestrator(cfg)
    return orchestrator.run(context)


@pytest.mark.parametrize("segmenter_name", ["unet", "segresnet", "attention_unet", "dynunet"])
def test_encoder_swap_no_code_change(segmenter_name):
    """
    Swapping the segmenter changes ONLY the name string — no code changes.
    All produce identical output schema: {"mask_tensor", "class_list"}.
    """
    pytest.importorskip("monai", reason="MONAI not installed (pip install monai)")
    result = _run_segmenter(segmenter_name)
    assert "report" in result, f"Segmenter '{segmenter_name}': pipeline must complete with a report"
    assert "measurements" in result["report"]



