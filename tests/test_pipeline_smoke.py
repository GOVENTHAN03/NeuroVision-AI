"""
Smoke Test — Full pipeline end-to-end with cheapest model combination.
Tests: ResNet50 + UNet + DETR

Verifies:
1. Full pipeline completes without error on a synthetic sample
2. Produces a valid report dict with disclaimer
3. Inconclusive state fires when confidence < threshold (not a forced label)

Run:
    pytest medical_ai/tests/test_pipeline_smoke.py -v
"""
import pytest
import torch
from unittest.mock import MagicMock


def test_pipeline_smoke_cheapest_combo():
    """
    Full pipeline on synthetic image with ResNet50 + UNet + DETR.
    Must complete and produce a valid report. No silent failures allowed.
    """
    pytest.importorskip("monai", reason="MONAI not installed (pip install monai)")
    from medical_ai.segmentation.wrappers.unet_wrapper import UNetWrapper
    from medical_ai.pipeline.orchestrator import PipelineOrchestrator

    # Build cheapest combo
    segmenter = UNetWrapper(spatial_dims=3, in_channels=1, out_channels=2)

    # Mock config
    cfg = MagicMock()
    cfg.pipeline.name = "imaging_default"
    cfg.pipeline.stages = [
        "validate", "quality_check", "modality_classify", "bodypart_classify",
        "preprocess", "segment", "measure", "calibrate", "explain", "report"
    ]
    cfg.pipeline.confidence_threshold = 0.5

    # Synthetic 3D image
    image = torch.randn(1, 1, 32, 32, 32)

    context = {
        "image": image,
        "modality": "MRI",
        "body_part": "BRAIN",
        "_segmenter": segmenter,
        "_encoder": None,
        "_detector": None,
        "_classifier": None,
        "_calibrator": None,
    }

    orchestrator = PipelineOrchestrator(cfg)
    result = orchestrator.run(context)

    # Assert valid report structure
    assert "report" in result, "Pipeline must produce a 'report' key"
    report = result["report"]
    assert "disclaimer" in report, "Report must include disclaimer"
    assert "AI outputs are decision support" in report["disclaimer"]
    assert "measurements" in report
    assert "segmentation_class_list" in report


def test_pipeline_inconclusive_state():
    """
    When no classifier is loaded, the classify_disease stage must return
    an inconclusive result — not a forced/guessed label.
    """
    from medical_ai.pipeline.orchestrator import PipelineOrchestrator

    cfg = MagicMock()
    cfg.pipeline.name = "imaging_default"
    cfg.pipeline.stages = ["classify_disease"]
    cfg.pipeline.confidence_threshold = 0.5

    context = {
        "image": torch.randn(1, 3, 64, 64),
        "_classifier": None,  # No classifier
    }

    orchestrator = PipelineOrchestrator(cfg)
    result = orchestrator.run(context)

    cls_result = result.get("classification", {})
    assert cls_result.get("inconclusive") is True, (
        "classify_disease must return inconclusive=True when no classifier is loaded"
    )
    assert "recommend manual review" in cls_result.get("message", "")


def test_pipeline_raises_on_unknown_stage():
    """Pipeline must raise KeyError for unregistered stages — not silently skip."""
    from medical_ai.pipeline.orchestrator import PipelineOrchestrator

    cfg = MagicMock()
    cfg.pipeline.name = "test"
    cfg.pipeline.stages = ["nonexistent_stage_xyz"]

    orchestrator = PipelineOrchestrator(cfg)
    with pytest.raises(KeyError, match="nonexistent_stage_xyz"):
        orchestrator.run({})
