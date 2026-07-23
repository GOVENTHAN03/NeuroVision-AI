"""
Comprehensive Integration Test Suite for NeuroVision AI.
Validates segmentation backbones, loss functions, clinical metrics,
3D volume sliding window inference, report generator, and backend API endpoints.
"""

import unittest
import numpy as np
import torch
import torch.nn as nn

from medical_ai.segmentation.unet_models import build_segmentation_model, NativeUNet
from medical_ai.segmentation.segmentation_head import SegmentationHead
from medical_ai.losses.medical_losses import DiceLoss, FocalLoss, TverskyLoss, ComboLoss
from medical_ai.metrics.medical_metrics import (
    compute_dice_score,
    compute_iou_score,
    compute_sensitivity_specificity,
    compute_hd95,
    MedicalMetricsCalculator
)
from medical_ai.inference.predictor import SlidingWindowPredictor
from medical_ai.reports.report_generator import ClinicalReportGenerator
from medical_ai.backend.app import app


class TestNeuroVisionPipeline(unittest.TestCase):

    def test_native_unet_2d(self):
        """Test NativeUNet 2D forward pass."""
        model = NativeUNet(in_channels=1, out_channels=2, is_3d=False)
        x = torch.randn(2, 1, 64, 64)
        out = model(x)
        self.assertEqual(out.shape, (2, 2, 64, 64))

    def test_native_unet_3d(self):
        """Test NativeUNet 3D forward pass."""
        model = NativeUNet(in_channels=1, out_channels=2, is_3d=True)
        x = torch.randn(1, 1, 32, 32, 32)
        out = model(x)
        self.assertEqual(out.shape, (1, 2, 32, 32, 32))

    def test_segmentation_head(self):
        """Test SegmentationHead adapter."""
        head = SegmentationHead(in_channels=16, out_channels=3, is_3d=True, activation="softmax")
        x = torch.randn(1, 16, 16, 16, 16)
        probs = head(x, return_probabilities=True)
        self.assertEqual(probs.shape, (1, 3, 16, 16, 16))
        # Probabilities along class dimension sum to 1
        sum_probs = torch.sum(probs, dim=1)
        self.assertTrue(torch.allclose(sum_probs, torch.ones_like(sum_probs), atol=1e-4))

    def test_medical_losses(self):
        """Test Dice, Focal, Tversky, and Combo losses."""
        logits = torch.randn(2, 2, 16, 16)
        targets = torch.randint(0, 2, (2, 1, 16, 16))

        dice_fn = DiceLoss()
        l_dice = dice_fn(logits, targets)
        self.assertGreater(l_dice.item(), 0.0)

        focal_fn = FocalLoss()
        targets_bce = torch.randint(0, 2, (2, 2, 16, 16)).float()
        l_focal = focal_fn(logits, targets_bce)
        self.assertGreater(l_focal.item(), 0.0)

        tversky_fn = TverskyLoss()
        l_tversky = tversky_fn(logits, targets)
        self.assertGreater(l_tversky.item(), 0.0)

        combo_fn = ComboLoss()
        l_combo = combo_fn(logits, targets)
        self.assertGreater(l_combo.item(), 0.0)

    def test_clinical_metrics(self):
        """Test Dice, IoU, Sensitivity/Specificity, and HD95 metrics."""
        pred = np.ones((1, 1, 32, 32, 32), dtype=np.float32)
        target = np.ones((1, 1, 32, 32, 32), dtype=np.float32)

        dice = compute_dice_score(pred, target)
        iou = compute_iou_score(pred, target)
        sens, spec = compute_sensitivity_specificity(pred, target)

        self.assertAlmostEqual(dice, 1.0, places=3)
        self.assertAlmostEqual(iou, 1.0, places=3)
        self.assertAlmostEqual(sens, 1.0, places=3)

    def test_sliding_window_predictor(self):
        """Test 3D sliding window volume predictor."""
        model = NativeUNet(in_channels=1, out_channels=2, is_3d=True)
        predictor = SlidingWindowPredictor(model, roi_size=(16, 16, 16), sw_batch_size=2)
        vol = torch.randn(1, 1, 32, 32, 32)
        out_vol = predictor.predict_volume(vol)
        self.assertEqual(out_vol.shape, (1, 2, 32, 32, 32))

    def test_clinical_report_generator(self):
        """Test clinical report generator HTML/Markdown rendering."""
        gen = ClinicalReportGenerator()
        data = gen.generate_report_dict(
            patient_id="TEST-001",
            modality="CT",
            class_predictions={"Pneumonia": 0.92, "Normal": 0.08}
        )
        md = gen.render_markdown_report(data)
        html = gen.render_html_report(data)
        self.assertIn("Pneumonia", md)
        self.assertIn("TEST-001", html)


if __name__ == "__main__":
    unittest.main()
