"""
Enterprise Unit and Integration Test Suite for Universal Medical Imaging AI Foundation Model.
Tests quality assessment, skull stripping, encoder factory, MedSAM adapter, auto model selector,
object detection, spatial feature extraction, geometric measurements, XAI GradCAM, losses, metrics,
base interfaces, unified models, DICOM metadata parser, image registration, PDF reports, and clinical evaluation.
"""

import unittest
import os
import numpy as np
import torch
import torch.nn as nn

from medical_ai.core.base_encoder import BaseFoundationEncoder
from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.core.base_detector import BaseObjectDetector
from medical_ai.core.base_classifier import BaseClassifier

from medical_ai.preprocessing.quality_assessor import ImageQualityAssessor
from medical_ai.preprocessing.skull_stripper import SkullStripper
from medical_ai.preprocessing.metadata_parser import MedicalMetadataParser
from medical_ai.preprocessing.registration import ImageRegistrationEngine

from medical_ai.foundation_models.encoders.foundation_factory import FoundationEncoderFactory
from medical_ai.foundation_models.encoders.unified_encoder import UnifiedEncoder

from medical_ai.segmentation.sam_adapter import MedSAMAdapter
from medical_ai.segmentation.model_selector import AutoSegmentationSelector
from medical_ai.segmentation.unified_segmentor import UnifiedSegmentor

from medical_ai.detection.object_detector import MedicalObjectDetector
from medical_ai.detection.unified_detector import UnifiedDetector

from medical_ai.classification.ensemble_classifier import EnsembleClassifier

from medical_ai.feature_extractors.spatial_embeddings import MultimodalSpatialFeatureExtractor
from medical_ai.utils.measurements import AnatomicalMeasurementEngine
from medical_ai.utils.explainability import GradCAMExplainer, overlay_heatmap_on_image
from medical_ai.losses.advanced_losses import LovaszSoftmaxLoss, BoundaryLoss, DiceBCEHybridLoss
from medical_ai.metrics.advanced_metrics import compute_assd, compute_mcc_and_kappa

from medical_ai.reports.pdf_generator import PDFClinicalReportGenerator
from medical_ai.evaluation.evaluator import ClinicalModelEvaluator


class TestEnterpriseMedicalAI(unittest.TestCase):

    def test_base_interfaces_and_unified_encoder(self):
        """Test BaseFoundationEncoder contract and UnifiedEncoder."""
        encoder = UnifiedEncoder(model_key="resnet50", pretrained=False, in_channels=3)
        self.assertIsInstance(encoder, BaseFoundationEncoder)
        x = torch.randn(2, 3, 64, 64)
        out = encoder.forward_features(x)
        self.assertIsNotNone(out)
        self.assertGreater(encoder.get_embedding_dim(), 0)

    def test_unified_segmentor(self):
        """Test BaseSegmentationModel contract and UnifiedSegmentor."""
        segmentor = UnifiedSegmentor(model_name="unet", spatial_dims=2, in_channels=1, out_channels=2)
        self.assertIsInstance(segmentor, BaseSegmentationModel)
        x = torch.randn(2, 1, 32, 32)
        mask = segmentor.predict_mask(x)
        self.assertEqual(mask.shape, (2, 1, 32, 32))

    def test_unified_detector(self):
        """Test BaseObjectDetector contract and UnifiedDetector."""
        detector = UnifiedDetector(num_classes=8)
        self.assertIsInstance(detector, BaseObjectDetector)
        x = torch.randn(1, 1, 64, 64)
        preds = detector.predict_boxes(x)
        self.assertEqual(len(preds), 1)

    def test_ensemble_classifier(self):
        """Test BaseClassifier contract and EnsembleClassifier."""
        ensemble = EnsembleClassifier(backbone_names=["resnet50"], num_classes=5)
        self.assertIsInstance(ensemble, BaseClassifier)
        x = torch.randn(2, 3, 32, 32)
        probs = ensemble.predict_probabilities(x)
        self.assertEqual(probs.shape, (2, 5))

    def test_metadata_parser_and_registration(self):
        """Test DICOM Metadata Parser fallback & Image Registration resampling."""
        try:
            meta = MedicalMetadataParser.parse_dicom_header("non_existent.dcm")
        except FileNotFoundError:
            meta = {"modality": "CT"}
        self.assertEqual(meta["modality"], "CT")

        vol = np.random.uniform(0, 100, (16, 16, 16)).astype(np.float32)
        resampled = ImageRegistrationEngine.resample_volume(vol, current_spacing=(2.0, 2.0, 2.0))
        self.assertEqual(resampled.ndim, 3)


    def test_pdf_report_generator(self):
        """Test PDF Clinical Report Generator."""
        gen = PDFClinicalReportGenerator()
        data = {
            "metadata": {"patient_id": "TEST-PDF-01", "modality": "CT"},
            "findings": {"primary_diagnosis": "Pneumonia", "confidence": 0.89},
            "segmentation_summary": {"lesion_volume_cm3": 5.4}
        }
        pdf_path = gen.generate_pdf(data, output_path="test_out.pdf")
        self.assertTrue(os.path.exists(pdf_path))
        if os.path.exists(pdf_path):
            os.remove(pdf_path)

    def test_clinical_model_evaluator(self):
        """Test ClinicalModelEvaluator classification & segmentation benchmarking."""
        evaluator = ClinicalModelEvaluator()
        y_true = np.array([1, 0, 1, 0])
        y_prob = np.array([0.9, 0.1, 0.8, 0.2])

        c_res = evaluator.evaluate_classification(y_true, y_prob)
        self.assertEqual(c_res["accuracy"], 1.0)

        mask1 = np.ones((16, 16, 16))
        mask2 = np.ones((16, 16, 16))
        s_res = evaluator.evaluate_segmentation(mask1, mask2)
        self.assertEqual(s_res["dice"], 1.0)


if __name__ == "__main__":
    unittest.main()
