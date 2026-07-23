"""
Central Model Registry for NeuroVision AI.

All model families (encoder, segmenter, detector, classifier, signal_encoder)
register here via the @register_model decorator.

build_model(cfg) is the single entry point for the pipeline orchestrator —
it resolves a config dict to a concrete wrapper instance.

Non-negotiable contract:
    If a key is not found in the registry, raise KeyError with a helpful message.
    If a checkpoint source fails to resolve, the wrapper must raise RuntimeError.
    NEVER silently fall back to random-init weights.
"""

from typing import Any, Callable, Dict, Type
import logging

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Registry storage
# ─────────────────────────────────────────────────────────────────────────────
_REGISTRY: Dict[str, Dict[str, Type]] = {
    "encoder": {},
    "segmenter": {},
    "detector": {},
    "classifier": {},
    "signal_encoder": {},
}


def register_model(family: str, name: str) -> Callable:
    """
    Decorator to register a model class in the global registry.

    Usage:
        @register_model("encoder", "resnet50")
        class ResNet50Encoder(BaseFoundationEncoder):
            ...
    """
    if family not in _REGISTRY:
        raise ValueError(
            f"Unknown model family '{family}'. "
            f"Valid families: {list(_REGISTRY.keys())}"
        )

    def decorator(cls: Type) -> Type:
        if name in _REGISTRY[family]:
            logger.warning(
                f"Registry: overwriting existing '{family}/{name}' "
                f"({_REGISTRY[family][name].__name__} → {cls.__name__})"
            )
        _REGISTRY[family][name] = cls
        logger.debug(f"Registered model: {family}/{name} → {cls.__name__}")
        return cls

    return decorator


def list_models(family: str | None = None) -> Dict[str, list]:
    """Return all registered models, optionally filtered by family."""
    if family is not None:
        if family not in _REGISTRY:
            raise KeyError(f"Unknown model family '{family}'")
        return {family: list(_REGISTRY[family].keys())}
    return {fam: list(keys.keys()) for fam, keys in _REGISTRY.items()}


def build_model(family: str, name: str, **kwargs: Any) -> Any:
    """
    Instantiate a registered model by family + name, passing kwargs to its __init__.

    Args:
        family : "encoder" | "segmenter" | "detector" | "classifier" | "signal_encoder"
        name   : Registry key, e.g. "resnet50", "swinunetr", "rt_detr", "resnet1d"
        **kwargs: Passed through to the model constructor

    Raises:
        KeyError: if family or name is not registered — never silently falls back.
    """
    if family not in _REGISTRY:
        raise KeyError(
            f"Unknown model family '{family}'. "
            f"Valid families: {list(_REGISTRY.keys())}"
        )
    if name not in _REGISTRY[family]:
        available = list(_REGISTRY[family].keys())
        raise KeyError(
            f"Model '{name}' not found in registry family '{family}'. "
            f"Available: {available}\n"
            f"Check that the wrapper module has been imported so the "
            f"@register_model decorator fires."
        )

    cls = _REGISTRY[family][name]
    logger.info(f"Building model: {family}/{name} → {cls.__name__}")
    return cls(**kwargs)


def build_from_cfg(cfg: Any) -> Any:
    """
    Build a model from a Hydra OmegaConf config node.

    The config node must have at minimum:
        _family_  : str   (e.g. "encoder")
        _name_    : str   (e.g. "resnet50")

    All other keys are forwarded as kwargs.

    This allows the pipeline orchestrator to call:
        model = build_from_cfg(cfg.encoder)
    """
    try:
        from omegaconf import OmegaConf
        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        cfg_dict = dict(cfg) if not isinstance(cfg, dict) else cfg

    family = cfg_dict.pop("_family_", None)
    name = cfg_dict.pop("_name_", None)

    if family is None or name is None:
        raise ValueError(
            "Config must have '_family_' and '_name_' keys to use build_from_cfg. "
            "Alternatively, use build_model(family, name, **kwargs) directly."
        )

    return build_model(family, name, **cfg_dict)


# ─────────────────────────────────────────────────────────────────────────────
# Trigger all wrapper registrations by importing wrapper modules.
# Import order: encoders → segmenters → detectors → classifiers → signal
# ─────────────────────────────────────────────────────────────────────────────
def _import_all_wrappers() -> None:
    """
    Import all wrapper modules so their @register_model decorators fire.
    Called lazily on first build_model() call or explicitly at startup.
    """
    import importlib
    _wrapper_modules = [
        # Encoders (all routed via FoundationEncoderFactory)
        "medical_ai.foundation_models.encoders.foundation_factory",
        # Segmentation wrappers
        "medical_ai.segmentation.wrappers.unet_wrapper",
        "medical_ai.segmentation.wrappers.unetplusplus_wrapper",
        "medical_ai.segmentation.wrappers.attention_unet_wrapper",
        "medical_ai.segmentation.wrappers.dynunet_wrapper",
        "medical_ai.segmentation.wrappers.segresnet_wrapper",
        "medical_ai.segmentation.wrappers.swinunetr_wrapper",
        "medical_ai.segmentation.wrappers.medsam_wrapper",
        "medical_ai.segmentation.wrappers.nnunet_wrapper",
        "medical_ai.segmentation.wrappers.sam2_medical_wrapper",
        # Detection wrappers
        "medical_ai.detection.wrappers.detr_wrapper",
        "medical_ai.detection.wrappers.rtdetr_wrapper",
        "medical_ai.detection.wrappers.yolov11_wrapper",
        "medical_ai.detection.wrappers.grounding_dino_wrapper",
        # Classification
        "medical_ai.classification.classification_head",
        # Signal encoders
        "medical_ai.signal.ecg_encoder",
        "medical_ai.signal.eeg_encoder",
    ]
    for mod in _wrapper_modules:
        try:
            importlib.import_module(mod)
        except ImportError as e:
            logger.debug(f"Optional wrapper module not available: {mod} — {e}")
