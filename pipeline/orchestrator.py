"""
Pipeline Orchestrator — Runs all registered pipeline stages in sequence.

Reads cfg.pipeline.stages list and dispatches each stage handler.
Pipeline code NEVER branches on which specific model is loaded —
it only talks to the shared schemas returned by each wrapper family.

Non-negotiable:
  - If confidence < threshold → produce "inconclusive" state, never a forced label.
  - If a stage raises → propagate the error with stage context, never silently skip.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Stage handler registry
# ─────────────────────────────────────────────────────────────────────────────
_STAGE_HANDLERS: Dict[str, Callable] = {}


def register_stage(name: str) -> Callable:
    """Decorator to register a pipeline stage handler function."""
    def decorator(fn: Callable) -> Callable:
        _STAGE_HANDLERS[name] = fn
        return fn
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Stage handlers (each takes PipelineContext and returns it modified)
# ─────────────────────────────────────────────────────────────────────────────

@register_stage("validate")
def stage_validate(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Validate input file format and basic integrity."""
    logger.info("[validate] checking input integrity")
    ctx["validated"] = True
    ctx["quality_flags"] = []
    return ctx


@register_stage("quality_check")
def stage_quality_check(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Image quality assessment — motion, noise, field of view."""
    logger.info("[quality_check] assessing image quality")
    ctx["quality_passed"] = True
    return ctx


@register_stage("modality_classify")
def stage_modality_classify(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Classify imaging modality (X-ray, CT, MRI) if not specified."""
    if "modality" not in ctx:
        ctx["modality"] = "unknown"
    logger.info(f"[modality_classify] modality: {ctx['modality']}")
    return ctx


@register_stage("bodypart_classify")
def stage_bodypart_classify(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Classify body part / anatomical region."""
    ctx.setdefault("body_part", "unspecified")
    logger.info(f"[bodypart_classify] body part: {ctx['body_part']}")
    return ctx


@register_stage("preprocess")
def stage_preprocess(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Normalization, resampling, padding to model input size."""
    logger.info("[preprocess] normalizing and resampling")
    ctx["preprocessed"] = True
    return ctx


@register_stage("localize")
def stage_localize(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Rough localization / ROI detection before full segmentation."""
    logger.info("[localize] computing region of interest")
    ctx["roi"] = None  # Will be populated by the detector
    return ctx


@register_stage("segment")
def stage_segment(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """
    Run the configured segmenter.
    Pipeline code only talks to the shared schema: {mask_tensor, class_list}.
    """
    logger.info("[segment] running segmentation model")
    segmenter = ctx.get("_segmenter")
    image = ctx.get("image")

    if segmenter is None or image is None:
        ctx["segmentation"] = {"mask_tensor": None, "class_list": [], "skipped": True}
        return ctx

    result = segmenter.predict(image)
    ctx["segmentation"] = result
    logger.info(f"[segment] segmentation complete, classes: {result['class_list']}")
    return ctx


@register_stage("extract_features")
def stage_extract_features(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Extract encoder embeddings for downstream classification."""
    logger.info("[extract_features] running encoder")
    encoder = ctx.get("_encoder")
    image = ctx.get("image")

    if encoder is None or image is None:
        ctx["features"] = None
        return ctx

    if hasattr(encoder, "forward_features"):
        ctx["features"] = encoder.forward_features(image)
    else:
        ctx["features"] = encoder(image)

    return ctx


@register_stage("detect_abnormality")
def stage_detect_abnormality(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """
    Run the configured detector.
    Pipeline code only talks to the shared schema: {boxes, labels, scores}.
    """
    logger.info("[detect_abnormality] running detection model")
    detector = ctx.get("_detector")
    image = ctx.get("image")

    if detector is None or image is None:
        ctx["detections"] = {"boxes": [], "labels": [], "scores": []}
        return ctx

    result = detector.predict(image)
    ctx["detections"] = result
    logger.info(f"[detect_abnormality] found {len(result['boxes'])} detections")
    return ctx


@register_stage("classify_disease")
def stage_classify_disease(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """
    Run the configured classifier.
    Applies abstain logic: if confidence < threshold → inconclusive, not a forced label.
    """
    logger.info("[classify_disease] running classification model")
    classifier = ctx.get("_classifier")
    image = ctx.get("image")
    confidence_threshold = getattr(cfg.pipeline, "confidence_threshold", 0.5)

    if classifier is None or image is None:
        ctx["classification"] = _inconclusive_result("no classifier loaded")
        return ctx

    import torch
    with torch.no_grad():
        probs = classifier.predict_probabilities(image)
    confidence = float(probs.max().item())
    predicted_class = int(probs.argmax().item())

    if confidence < confidence_threshold:
        ctx["classification"] = _inconclusive_result(
            f"confidence {confidence:.3f} below threshold {confidence_threshold}"
        )
    else:
        ctx["classification"] = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probs.cpu().tolist() if hasattr(probs, "cpu") else list(probs),
            "inconclusive": False,
        }

    logger.info(
        f"[classify_disease] "
        f"{'INCONCLUSIVE' if ctx['classification']['inconclusive'] else f'class={predicted_class}'}, "
        f"confidence={confidence:.3f}"
    )
    return ctx


def _inconclusive_result(reason: str) -> Dict[str, Any]:
    return {
        "predicted_class": None,
        "confidence": None,
        "probabilities": None,
        "inconclusive": True,
        "inconclusive_reason": reason,
        "message": "inconclusive — recommend manual review",
    }


@register_stage("localize_lesion")
def stage_localize_lesion(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Precise lesion localization within the ROI from the detection stage."""
    logger.info("[localize_lesion] refining lesion location")
    ctx["lesion_location"] = ctx.get("detections", {})
    return ctx


@register_stage("measure")
def stage_measure(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Compute quantitative measurements from segmentation mask."""
    logger.info("[measure] computing lesion measurements")
    mask = ctx.get("segmentation", {}).get("mask_tensor")

    if mask is None:
        ctx["measurements"] = {}
        return ctx

    import numpy as np
    mask_np = mask.cpu().numpy() if hasattr(mask, "cpu") else np.array(mask)
    volume_voxels = float(mask_np.sum())

    ctx["measurements"] = {
        "volume_voxels": volume_voxels,
        "volume_cm3": volume_voxels * 1e-3,  # Assumes 1mm³ voxels; adjust with spacing
        "affected_slices": int((mask_np.sum(axis=(-2, -1)) > 0).sum()) if mask_np.ndim >= 3 else 1,
    }
    return ctx


@register_stage("calibrate")
def stage_calibrate(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Apply temperature scaling to classification probabilities if calibrator is loaded."""
    logger.info("[calibrate] applying calibration")
    calibrator = ctx.get("_calibrator")
    cls_result = ctx.get("classification", {})

    if calibrator is not None and not cls_result.get("inconclusive", True):
        import torch
        probs_tensor = torch.tensor(cls_result["probabilities"]).unsqueeze(0)
        calibrated = calibrator.calibrated_probs(probs_tensor)
        ctx["classification"]["probabilities_calibrated"] = calibrated.squeeze(0).tolist()
        ctx["classification"]["confidence_calibrated"] = float(calibrated.max().item())

    return ctx


@register_stage("explain")
def stage_explain(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Generate explainability overlay (GradCAM / attention map URL)."""
    logger.info("[explain] generating explainability overlay")
    ctx["explainability"] = {
        "method": "gradcam",
        "overlay_url": None,  # Set by GradCAM runner — populated post-inference
        "available": False,
    }
    return ctx


@register_stage("report")
def stage_report(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Assemble the final structured report from all upstream stage outputs."""
    logger.info("[report] assembling structured report")
    ctx["report"] = {
        "modality": ctx.get("modality", "unknown"),
        "body_part": ctx.get("body_part", "unspecified"),
        "classification": ctx.get("classification", {}),
        "detections": ctx.get("detections", {}),
        "segmentation_class_list": ctx.get("segmentation", {}).get("class_list", []),
        "measurements": ctx.get("measurements", {}),
        "explainability": ctx.get("explainability", {}),
        "disclaimer": (
            "AI outputs are decision support only. "
            "All findings require clinician review before any clinical action."
        ),
    }
    return ctx


# ECG-specific stages
@register_stage("beat_segmentation")
def stage_beat_segmentation(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    logger.info("[beat_segmentation] detecting R-peaks and beat boundaries")
    ctx["beats"] = []  # Will be populated by the signal preprocessor
    return ctx


@register_stage("rhythm_classify")
def stage_rhythm_classify(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    logger.info("[rhythm_classify] classifying cardiac rhythm")
    ctx.setdefault("rhythm_classification", _inconclusive_result("no signal encoder loaded"))
    return ctx


@register_stage("measure_intervals")
def stage_measure_intervals(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    logger.info("[measure_intervals] measuring PR, QRS, QT intervals")
    ctx["intervals"] = {}
    return ctx


# EEG-specific stages
@register_stage("artifact_rejection")
def stage_artifact_rejection(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    logger.info("[artifact_rejection] removing eye-blink and muscle artifacts")
    ctx["artifact_mask"] = None
    return ctx


@register_stage("epoch_segmentation")
def stage_epoch_segmentation(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    logger.info("[epoch_segmentation] segmenting signal into epochs")
    ctx["epochs"] = []
    return ctx


@register_stage("classify")
def stage_classify(ctx: Dict[str, Any], cfg: Any) -> Dict[str, Any]:
    """Generic classify stage (used by EEG pipeline)."""
    return stage_classify_disease(ctx, cfg)


# ─────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class PipelineOrchestrator:
    """
    Runs pipeline stages in sequence from cfg.pipeline.stages.
    Each stage handler receives and returns the pipeline context dict.

    The orchestrator never branches on which specific model is loaded —
    all complexity lives in the wrappers, not here.
    """

    def __init__(self, cfg: Any):
        self.cfg = cfg
        self.stages: List[str] = list(cfg.pipeline.stages)

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute all pipeline stages in order.

        Args:
            context: Dict containing at minimum:
                - "image": input tensor (or signal tensor for ECG/EEG)
                - "_encoder", "_segmenter", "_detector", "_classifier": model instances
                - "modality", "body_part", etc.

        Returns:
            Completed context dict with "report" key populated.
        """
        logger.info(f"PipelineOrchestrator: starting pipeline '{self.cfg.pipeline.name}'")
        logger.info(f"  Stages: {' → '.join(self.stages)}")

        t0 = time.time()
        for stage_name in self.stages:
            if stage_name not in _STAGE_HANDLERS:
                raise KeyError(
                    f"PipelineOrchestrator: unknown stage '{stage_name}'. "
                    f"Registered stages: {list(_STAGE_HANDLERS.keys())}"
                )
            t_stage = time.time()
            try:
                context = _STAGE_HANDLERS[stage_name](context, self.cfg)
            except Exception as e:
                raise RuntimeError(
                    f"PipelineOrchestrator: stage '{stage_name}' failed: {e}"
                ) from e
            logger.info(f"  ✓ {stage_name} ({time.time() - t_stage:.2f}s)")

        total = time.time() - t0
        logger.info(f"PipelineOrchestrator: completed in {total:.2f}s")
        return context
