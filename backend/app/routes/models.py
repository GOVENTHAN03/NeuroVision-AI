"""
Real model-registry API for NeuroVision AI.

Exposes the actual models registered in ``medical_ai.models.registry``
(the 17 production models: 3D-GAN, U-Net variants, DeepVoxels, etc.)
instead of the previous hard-coded mock list.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from medical_ai.models.registry import get_model_class, list_available_models

# ---------------------------------------------------------------------------
# Curated metadata so the UI can display accurate, real information about each
# registered model. ``input_type`` drives synthetic-inference input generation.
# ---------------------------------------------------------------------------
MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    "3dunet": {
        "name": "PyTorch-3DUnet",
        "type": "3D Segmentation",
        "framework": "PyTorch-3DUnet",
        "input_type": "3d",
        "description": "Volumetric 3D U-Net for multi-organ / tumor segmentation.",
    },
    "chexnet": {
        "name": "CheXNet",
        "type": "2D Classification",
        "framework": "DenseNet-121",
        "input_type": "2d",
        "description": "14-pathology chest X-ray classifier (CXR).",
    },
    "deepvoxels": {
        "name": "DeepVoxels",
        "type": "Neural Rendering",
        "framework": "DeepVoxels",
        "input_type": "3d",
        "description": "Learned 3D scene representation for novel-view synthesis.",
    },
    "efficientnet_b0": {
        "name": "EfficientNet-B0",
        "type": "2D Classification",
        "framework": "EfficientNet-B0",
        "input_type": "2d",
        "description": "Lightweight 2D image classifier for medical films.",
    },
    "gan_superresolution": {
        "name": "GAN Super-Resolution",
        "type": "Super-Resolution",
        "framework": "3D GAN-SR",
        "input_type": "3d",
        "description": "3D GAN that upsamples low-resolution medical volumes.",
    },
    "instant3d_codes": {
        "name": "Instant3D",
        "type": "3D Generation",
        "framework": "Instant3D",
        "input_type": "3d",
        "description": "Text/image conditioned 3D asset generation.",
    },
    "lee_3dunet": {
        "name": "Lee 3DUNet",
        "type": "3D Segmentation",
        "framework": "lee-zq/3DUNet-Pytorch",
        "input_type": "3d",
        "description": "3D U-Net segmentation (LiTS-style abdominal volumes).",
    },
    "mesh_voxelization": {
        "name": "Mesh-Voxelization",
        "type": "Mesh <-> Voxel",
        "framework": "Mesh-Voxelization",
        "input_type": "3d",
        "description": "Converts between mesh surfaces and voxel grids.",
    },
    "milesial_unet": {
        "name": "Milesial U-Net",
        "type": "2D Segmentation",
        "framework": "milesial/Pytorch-UNet",
        "input_type": "2d",
        "description": "General-purpose 2D U-Net for image segmentation.",
    },
    "nnunet": {
        "name": "nnU-Net",
        "type": "3D Segmentation",
        "framework": "nnU-Net v2",
        "input_type": "3d",
        "description": "Self-configuring U-Net for biomedical segmentation.",
    },
    "ported_kaggle_cnn": {
        "name": "Kaggle CNN",
        "type": "2D Classification",
        "framework": "Ported Kaggle CNN",
        "input_type": "2d",
        "description": "CNN ported from a Kaggle medical-imaging notebook.",
    },
    "resnet50": {
        "name": "ResNet-50",
        "type": "2D Classification",
        "framework": "ResNet-50",
        "input_type": "2d",
        "description": "Deep residual network for 2D image classification.",
    },
    "swin_unetr": {
        "name": "SwinUNETR",
        "type": "3D Segmentation",
        "framework": "SwinUNETR",
        "input_type": "3d",
        "description": "Swin transformer encoder U-Net for 3D volumes.",
    },
    "transfusion": {
        "name": "TransFusion",
        "type": "3D Detection",
        "framework": "TransFusion",
        "input_type": "3d",
        "description": "Transformer-based 3D object detection in volumes.",
    },
    "vqgan_3d": {
        "name": "VQGAN-3D",
        "type": "3D Generation",
        "framework": "VQGAN-3D",
        "input_type": "3d",
        "description": "Vector-quantized GAN for 3D generative modelling.",
    },
    "xray_vision": {
        "name": "XRay-Vision",
        "type": "2D Classification",
        "framework": "XRay-Vision",
        "input_type": "2d",
        "description": "Chest / skeletal X-ray pathology classifier.",
    },
    "zhang_3dgan": {
        "name": "Zhang 3D-GAN",
        "type": "3D GAN",
        "framework": "Zhang 3D-GAN",
        "input_type": "3d",
        "description": "3D generative adversarial network for shape synthesis.",
    },
}


# ---------------------------------------------------------------------------
# Shared runtime state (active model selection + loaded-model cache).
# ---------------------------------------------------------------------------
_state_lock = threading.Lock()
active_model: Optional[str] = None
_model_cache: Dict[str, Any] = {}


def _get_classes(model_id: str) -> List[str]:
    """Best-effort retrieval of a model's output class list."""
    try:
        cls = get_model_class(model_id)
        inst = cls()
        classes = getattr(inst, "classes", None)
        if isinstance(classes, (list, tuple)):
            return [str(c) for c in classes]
    except Exception:
        pass
    md = MODEL_METADATA.get(model_id, {})
    return md.get("classes", [])


def _build_meta(model_id: str, is_active: bool) -> Dict[str, Any]:
    cls = get_model_class(model_id)
    md = MODEL_METADATA.get(model_id, {})
    name = md.get("name") or (getattr(cls, "name", None) if hasattr(cls, "name") else None) or model_id
    return {
        "id": model_id,
        "name": name,
        "type": md.get("type", "model"),
        "framework": md.get("framework", ""),
        "input_type": md.get("input_type", "3d"),
        "description": md.get("description", ""),
        "classes": _get_classes(model_id),
        "active": is_active,
    }


router = APIRouter(prefix="/models", tags=["models"])


class SwitchRequest(BaseModel):
    model_id: str


@router.get("/available")
def get_available_models() -> List[Dict[str, Any]]:
    """List every model actually registered in the registry."""
    global active_model
    available = list_available_models()
    if active_model is None and available:
        active_model = available[0]
    return [_build_meta(mid, mid == active_model) for mid in available]


@router.get("/current")
def get_current_model() -> Dict[str, Any]:
    """Return the currently selected active model."""
    global active_model
    available = list_available_models()
    if active_model is None and available:
        active_model = available[0]
    return {"current_model": active_model}


@router.post("/switch")
def switch_model(req: SwitchRequest) -> Dict[str, Any]:
    """Switch the globally active model used by default for inference."""
    global active_model
    if req.model_id not in list_available_models():
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model_id}")
    active_model = req.model_id
    return {"message": f"Switched to {req.model_id}", "current_model": active_model}


@router.get("/{model_id}/info")
def get_model_info(model_id: str) -> Dict[str, Any]:
    """Detailed metadata for a single registered model."""
    if model_id not in list_available_models():
        raise HTTPException(status_code=404, detail="Model not found")
    global active_model
    return _build_meta(model_id, model_id == active_model)
