"""
Models package init - dynamically imports available models.

Each model lives in its own subpackage with a `model.py` that registers
itself via the @register_model decorator. We import every known model
submodule so registration takes effect, catching and reporting failures
rather than breaking the whole package.
"""

from medical_ai.models.classifier_interface import TumorClassifier
from medical_ai.models.registry import (
    register_model,
    get_model_class,
    list_available_models,
)

# Models that expose their class at package level (via __init__.py)
_PKG_MODELS = [
    "xray_vision",
    "lee_3dunet",
]

# Models that register via a `model.py` submodule
_SUBMODULE_MODELS = [
    "ported_kaggle_cnn",
    "resnet50",
    "chexnet",
    "efficientnet_b0",
    "swin_unetr",
    "vqgan_3d",
    "transfusion",
    "nnunet",
    "instant3d_codes",
    "three_d_unet",
    "milesial_unet",
    "gan_superresolution",
    "zhang_3dgan",
    "deepvoxels",
]

# Models with a non-standard module filename (capital M)
_CAP_MODEL_MODULES = {
    "mesh_voxelization": "Model",
}


def _safe_import(import_str: str) -> bool:
    import importlib
    try:
        importlib.import_module(import_str)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[models] WARNING: failed to import {import_str}: {exc}")
        return False


for _name in _PKG_MODELS:
    _safe_import(f"medical_ai.models.{_name}")

for _name in _SUBMODULE_MODELS:
    _safe_import(f"medical_ai.models.{_name}.model")

for _name, _mod in _CAP_MODEL_MODULES.items():
    _safe_import(f"medical_ai.models.{_name}.{_mod}")

__all__ = [
    "TumorClassifier",
    "register_model",
    "get_model_class",
    "list_available_models",
]
