"""
End-to-End Inference Entry Point for NeuroVision AI.

Usage:
    # Default imaging pipeline
    python -m medical_ai.scripts.infer pipeline=default study_path=./sample.dcm output_dir=./results

    # ECG branch
    python -m medical_ai.scripts.infer pipeline=ecg_default signal_path=./sample.wfdb output_dir=./results

    # Override encoder without changing code
    python -m medical_ai.scripts.infer encoder=dinov2 detection=yolov11 study_path=./sample.dcm

    # Hydra multirun sweep across all encoders
    python -m medical_ai.scripts.infer -m encoder=rad_dino,biomedclip,dinov2,resnet50 study_path=./sample.dcm

Requires: pip install hydra-core omegaconf
"""
import os
import logging
import torch

logger = logging.getLogger(__name__)

try:
    import hydra
    from omegaconf import DictConfig, OmegaConf
    HYDRA_AVAILABLE = True
except ImportError:
    HYDRA_AVAILABLE = False
    logger.warning("hydra-core not installed. Run: pip install hydra-core omegaconf")


def run_inference(cfg, study_path: str, output_dir: str) -> dict:
    """
    Run the configured pipeline on a single study.
    All model selection happens via cfg — no code changes needed to swap models.
    """
    from medical_ai.pipeline.orchestrator import PipelineOrchestrator
    from medical_ai.segmentation.wrappers.unet_wrapper import UNetWrapper
    from medical_ai.registry import build_model

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    logger.info(f"Pipeline: {cfg.pipeline.name}")
    logger.info(f"Study: {study_path}")

    # Build models from config (no code branching — only config key changes)
    segmenter = build_model(
        "segmenter",
        getattr(cfg.get("segmentation", {}), "_name_", "unet"),
        spatial_dims=3, in_channels=1, out_channels=2,
    )

    # Load or generate a dummy input for demonstration
    # In production, replace with DICOM/NIfTI loader
    logger.info("Loading study (using synthetic tensor for demo — replace with real DICOM loader)")
    image = torch.randn(1, 1, 32, 32, 32, device=device)

    context = {
        "image": image,
        "modality": "MRI",
        "body_part": "BRAIN",
        "_segmenter": segmenter,
        "_encoder": None,
        "_detector": None,
        "_classifier": None,
        "_calibrator": None,
        "study_path": study_path,
    }

    orchestrator = PipelineOrchestrator(cfg)
    result = orchestrator.run(context)

    report = result.get("report", {})
    logger.info(f"Pipeline complete. Findings: {report.get('classification', {})}")
    logger.info(f"Disclaimer: {report.get('disclaimer', '')}")

    # Save report JSON
    import json
    report_path = os.path.join(output_dir, "report.json")

    # Convert tensors to serializable form
    def _serialize(obj):
        if isinstance(obj, torch.Tensor):
            return obj.cpu().tolist()
        if isinstance(obj, dict):
            return {k: _serialize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_serialize(i) for i in obj]
        return obj

    with open(report_path, "w") as f:
        json.dump(_serialize(report), f, indent=2)
    logger.info(f"Report saved to: {report_path}")

    return result


if HYDRA_AVAILABLE:
    @hydra.main(version_base=None, config_path="../configs", config_name="config")
    def main(cfg: DictConfig) -> None:
        study_path = cfg.get("study_path", "./sample_study.dcm")
        signal_path = cfg.get("signal_path", None)
        output_dir = cfg.get("output_dir", "./results")

        if signal_path:
            logger.info(f"ECG/EEG signal mode: {signal_path}")
        else:
            run_inference(cfg, study_path, output_dir)
else:
    def main():
        import sys
        print("hydra-core is required for infer.py. Run: pip install hydra-core omegaconf")
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main()
