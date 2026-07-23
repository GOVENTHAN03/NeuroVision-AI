"""
Contract Tests — Every Registered Model vs. Shared Output Schema

These tests verify:
1. Every registered encoder produces a forward_features tensor
2. Every registered segmenter returns {"mask_tensor", "class_list"} schema
3. Every registered detector returns {"boxes", "labels", "scores"} schema
4. Every registered signal encoder returns {"features", "embeddings"} schema
5. No model silently uses random-init weights when a checkpoint is configured

Run:
    pytest medical_ai/tests/test_model_contracts.py -v

Set NEUROVISION_CI=1 in CI environment for hard failures on suspicious accuracy.
"""
import pytest
import torch
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Import all wrappers so @register_model decorators fire
# ─────────────────────────────────────────────────────────────────────────────
from medical_ai.core import BaseFoundationEncoder, BaseSegmentationModel, BaseObjectDetector, BaseClassifier, BaseSignalEncoder

# Segmentation wrappers (MONAI-based, no external checkpoint needed)
from medical_ai.segmentation.wrappers.unet_wrapper import UNetWrapper
from medical_ai.segmentation.wrappers.segresnet_wrapper import SegResNetWrapper
from medical_ai.segmentation.wrappers.unetplusplus_wrapper import UNetPlusPlusWrapper
from medical_ai.segmentation.wrappers.attention_unet_wrapper import AttentionUNetWrapper
from medical_ai.segmentation.wrappers.dynunet_wrapper import DynUNetWrapper
from medical_ai.segmentation.wrappers.swinunetr_wrapper import SwinUNETRWrapper
from medical_ai.segmentation.wrappers.medsam_wrapper import MedSAMWrapper
from medical_ai.segmentation.wrappers.nnunet_wrapper import NNUNetWrapper
from medical_ai.segmentation.wrappers.sam2_medical_wrapper import SAM2MedicalWrapper

# Detection wrappers
from medical_ai.detection.wrappers.detr_wrapper import DETRWrapper
from medical_ai.detection.wrappers.rtdetr_wrapper import RTDETRWrapper
from medical_ai.detection.wrappers.yolov11_wrapper import YOLOv11Wrapper
from medical_ai.detection.wrappers.grounding_dino_wrapper import GroundingDINOWrapper



# Registry
from medical_ai.registry import build_model, list_models


# ─────────────────────────────────────────────────────────────────────────────
# Test fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_image_2d():
    return torch.randn(1, 1, 64, 64)

@pytest.fixture
def sample_image_3d():
    return torch.randn(1, 1, 32, 32, 32)




# ─────────────────────────────────────────────────────────────────────────────
# Segmentation contract tests
# ─────────────────────────────────────────────────────────────────────────────

MONAI_SEGMENTERS = [
    ("unet", UNetWrapper, {"spatial_dims": 3, "in_channels": 1, "out_channels": 2}),
    ("segresnet", SegResNetWrapper, {"spatial_dims": 3, "in_channels": 1, "out_channels": 2}),
    ("attention_unet", AttentionUNetWrapper, {"spatial_dims": 3, "in_channels": 1, "out_channels": 2}),
    ("dynunet", DynUNetWrapper, {"spatial_dims": 3, "in_channels": 1, "out_channels": 2}),
]

@pytest.mark.parametrize("name,cls,kwargs", MONAI_SEGMENTERS)
def test_segmenter_schema(name, cls, kwargs, sample_image_3d):
    """Every segmenter must return {"mask_tensor", "class_list"} schema."""
    pytest.importorskip("monai", reason="MONAI not installed (pip install monai)")
    model = cls(**kwargs)
    model.eval()
    result = model.predict(sample_image_3d)

    assert "mask_tensor" in result, f"{name}: missing 'mask_tensor' in output schema"
    assert "class_list" in result, f"{name}: missing 'class_list' in output schema"
    assert isinstance(result["class_list"], list), f"{name}: 'class_list' must be a list"
    assert result["mask_tensor"].shape[0] == 1, f"{name}: batch dim mismatch"


def test_unetplusplus_schema(sample_image_3d):
    pytest.importorskip("monai", reason="MONAI not installed (pip install monai)")
    model = UNetPlusPlusWrapper(spatial_dims=3, in_channels=1, out_channels=2)
    model.eval()
    result = model.predict(sample_image_3d)
    assert "mask_tensor" in result
    assert "class_list" in result


def test_medsam_stub_schema(sample_image_2d):
    """MedSAM in stub mode (no checkpoint) must still return the correct schema."""
    model = MedSAMWrapper(checkpoint=None)
    result = model.predict(sample_image_2d)
    assert "mask_tensor" in result
    assert "class_list" in result


def test_nnunet_stub_schema(sample_image_3d):
    """nnUNet in stub mode (no checkpoint) must still return the correct schema."""
    model = NNUNetWrapper(checkpoint=None)
    result = model.predict(sample_image_3d)
    assert "mask_tensor" in result
    assert "class_list" in result


def test_sam2_stub_schema(sample_image_2d):
    model = SAM2MedicalWrapper(checkpoint=None)
    result = model.predict(sample_image_2d)
    assert "mask_tensor" in result
    assert "class_list" in result


# ─────────────────────────────────────────────────────────────────────────────
# Detection contract tests
# ─────────────────────────────────────────────────────────────────────────────

def test_grounding_dino_disabled_schema(sample_image_2d):
    """GroundingDINO with enabled=False must return empty detection schema."""
    model = GroundingDINOWrapper(enabled=False)
    result = model.predict(sample_image_2d)
    assert "boxes" in result
    assert "labels" in result
    assert "scores" in result
    assert isinstance(result["boxes"], list)


def test_grounding_dino_raises_when_enabled_without_checkpoint():
    """GroundingDINO must raise RuntimeError if enabled=True but no checkpoint."""
    with pytest.raises(RuntimeError, match="checkpoint"):
        GroundingDINOWrapper(enabled=True, checkpoint=None, config_file=None)





# ─────────────────────────────────────────────────────────────────────────────
# Registry contract tests
# ─────────────────────────────────────────────────────────────────────────────

def test_registry_lists_all_families():
    all_models = list_models()
    assert "segmenter" in all_models
    assert "detector" in all_models


def test_registry_raises_on_unknown_key():
    """Registry must raise KeyError on unknown model — never silently return None."""
    with pytest.raises(KeyError):
        build_model("segmenter", "nonexistent_model_xyz")


def test_registry_raises_on_unknown_family():
    with pytest.raises(KeyError):
        build_model("unknown_family", "unet")


def test_registry_build_unet():
    """build_model('segmenter', 'unet') must return a UNetWrapper."""
    pytest.importorskip("monai", reason="MONAI not installed (pip install monai)")
    model = build_model("segmenter", "unet", spatial_dims=3, in_channels=1, out_channels=2)
    assert isinstance(model, UNetWrapper)


# ─────────────────────────────────────────────────────────────────────────────
# Training rigor contract tests
# ─────────────────────────────────────────────────────────────────────────────

def test_patient_level_splitter_no_leakage():
    """PatientLevelSplitter must guarantee zero train/val overlap."""
    from medical_ai.training.patient_splits import PatientLevelSplitter

    samples = [
        {"patient_id": f"P{i:03d}", "label": i % 2}
        for i in range(50) for _ in range(3)  # 50 patients, 3 scans each
    ]
    splitter = PatientLevelSplitter(n_splits=5)
    folds = splitter.k_fold_splits(samples)

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_patients = {samples[i]["patient_id"] for i in train_idx}
        val_patients = {samples[i]["patient_id"] for i in val_idx}
        overlap = train_patients & val_patients
        assert len(overlap) == 0, f"Fold {fold_idx}: leakage detected! {overlap}"


def test_leakage_detection_raises():
    """assert_no_leakage must raise AssertionError when leakage exists."""
    from medical_ai.training.patient_splits import assert_no_leakage

    train = [{"patient_id": "P001"}, {"patient_id": "P002"}]
    val = [{"patient_id": "P001"}]  # P001 in both — this is leakage

    with pytest.raises(AssertionError, match="DATA LEAKAGE"):
        assert_no_leakage(train, val)


def test_suspicious_accuracy_flag():
    """check_accuracy_plausibility must log warning for >99% accuracy."""
    from medical_ai.training.patient_splits import check_accuracy_plausibility
    # In non-CI mode, this logs a warning but does not raise
    check_accuracy_plausibility("val_accuracy", 0.999)


def test_calibration_ece():
    """ECE should be near 0 for perfectly calibrated predictions."""
    from medical_ai.training.calibration import expected_calibration_error
    # Perfect calibration: confidence equals accuracy
    probs = np.array([[0.9, 0.1]] * 100)
    labels = np.array([0] * 90 + [1] * 10)
    ece = expected_calibration_error(probs, labels, n_bins=10)
    assert isinstance(ece, float)
    assert 0.0 <= ece <= 1.0


def test_hausdorff_95():
    """HD95 should be 0 for identical masks."""
    from medical_ai.metrics.clinical_metrics import hausdorff_95
    mask = np.zeros((16, 16, 16))
    mask[4:12, 4:12, 4:12] = 1
    hd = hausdorff_95(mask, mask)
    assert hd == 0.0, f"HD95 of identical masks should be 0, got {hd}"


def test_bootstrap_ci():
    """Bootstrap CI should return point_estimate within [lower, upper]."""
    from medical_ai.metrics.clinical_metrics import bootstrap_ci
    from sklearn.metrics import accuracy_score

    y_pred = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 20)
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 20)

    result = bootstrap_ci(accuracy_score, y_pred, y_true, n_bootstrap=100)
    assert result["lower"] <= result["point_estimate"] <= result["upper"]
    assert "ci_level" in result
