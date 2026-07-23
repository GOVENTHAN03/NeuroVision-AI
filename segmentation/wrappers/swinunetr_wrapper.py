"""
SwinUNETR Wrapper — MONAI Bundle (BTCV Segmentation)
Shared output schema: {"mask_tensor": Tensor, "class_list": List[str]}

Note: The BTCV bundle was trained at >=32GB GPU memory at full 3D resolution.
Reduce img_size or use mixed precision if you have less than that.
"""
from typing import Dict, Any, List, Optional
import torch
import logging

from medical_ai.core.base_segmentation import BaseSegmentationModel
from medical_ai.registry import register_model

logger = logging.getLogger(__name__)

try:
    from monai.networks.nets import SwinUNETR
    MONAI_AVAILABLE = True
except ImportError:
    MONAI_AVAILABLE = False


@register_model("segmenter", "swinunetr")
class SwinUNETRWrapper(BaseSegmentationModel):
    """
    Wraps MONAI SwinUNETR.

    For the pretrained BTCV bundle, use:
        checkpoint = "swin_unetr_btcv_segmentation"
        source = "monai_bundle"

    The wrapper downloads the bundle via monai.bundle.load on first instantiation.
    If download fails, raises RuntimeError — never silently uses random weights.
    """

    def __init__(
        self,
        img_size: List[int] = None,
        in_channels: int = 1,
        out_channels: int = 14,
        feature_size: int = 48,
        use_checkpoint: bool = True,
        checkpoint: Optional[str] = None,
        source: str = "monai_bundle",
        **kwargs,
    ):
        super().__init__()
        if not MONAI_AVAILABLE:
            raise RuntimeError("MONAI is required for SwinUNETRWrapper. Run: pip install 'monai[fire]'")

        if img_size is None:
            img_size = [96, 96, 96]

        self.model = SwinUNETR(
            img_size=tuple(img_size),
            in_channels=in_channels,
            out_channels=out_channels,
            feature_size=feature_size,
            use_checkpoint=use_checkpoint,
        )
        self.out_channels = out_channels
        self.class_list = [f"class_{i}" for i in range(out_channels)]

        if checkpoint:
            if source == "monai_bundle":
                self._load_from_bundle(checkpoint)
            else:
                self._load_local_checkpoint(checkpoint)

    def _load_from_bundle(self, bundle_name: str) -> None:
        """Download and load weights from MONAI Model Zoo bundle."""
        try:
            import os
            from monai.bundle import load as bundle_load
            bundle_dir = os.path.join("bundles")
            os.makedirs(bundle_dir, exist_ok=True)
            logger.info(f"SwinUNETRWrapper: downloading bundle '{bundle_name}' to {bundle_dir}")
            bundle_load(bundle_name, bundle_dir=bundle_dir)
            # Load the checkpoint from the downloaded bundle
            ckpt_path = os.path.join(bundle_dir, bundle_name, "models", "model.pt")
            if os.path.exists(ckpt_path):
                state = torch.load(ckpt_path, map_location="cpu")
                self.model.load_state_dict(state, strict=False)
                logger.info(f"SwinUNETRWrapper: loaded bundle weights from {ckpt_path}")
            else:
                raise RuntimeError(
                    f"SwinUNETRWrapper: bundle downloaded but checkpoint not found at '{ckpt_path}'. "
                    f"Check bundle structure in {bundle_dir}/{bundle_name}/"
                )
        except Exception as e:
            raise RuntimeError(
                f"SwinUNETRWrapper: failed to load MONAI bundle '{bundle_name}': {e}\n"
                f"Refusing to continue with random-init weights."
            ) from e

    def _load_local_checkpoint(self, path: str) -> None:
        import os
        if not os.path.exists(path):
            raise RuntimeError(f"SwinUNETRWrapper: checkpoint not found at '{path}'.")
        state = torch.load(path, map_location="cpu")
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        self.model.load_state_dict(state, strict=False)
        logger.info(f"SwinUNETRWrapper: loaded local checkpoint from {path}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def predict_mask(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        with torch.no_grad():
            logits = self.forward(x)
            return (torch.softmax(logits, dim=1)[:, 1:] > threshold).float()

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> Dict[str, Any]:
        logits = self.forward(x)
        probs = torch.softmax(logits, dim=1)
        mask = (probs[:, 1:] > threshold).float()
        return {"mask_tensor": mask, "class_list": self.class_list, "logits": logits}
