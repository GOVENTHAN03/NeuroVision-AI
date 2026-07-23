"""
Custom Callbacks for Medical AI Training & Monitoring.
Includes Visual Prediction Logger, Clinical Metric Tracker, and Model Checkpointer.
"""

from typing import Any, Dict, Optional
import os
import torch
import logging

logger = logging.getLogger(__name__)

try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import Callback, ModelCheckpoint, EarlyStopping
    LIGHTNING_AVAILABLE = True
    ParentCallback = Callback
except ImportError:
    LIGHTNING_AVAILABLE = False
    ParentCallback = object
    logger.warning("pytorch_lightning not installed. Callbacks disabled.")


class MedicalPredictionLogger(ParentCallback):
    """
    Callback that logs sample 2D slice / 3D volume predictions during training validation.
    """
    def __init__(self, output_dir: str = "./logs/predictions", max_samples: int = 4):
        super().__init__()
        self.output_dir = output_dir
        self.max_samples = max_samples
        os.makedirs(self.output_dir, exist_ok=True)


def get_default_callbacks(
    checkpoint_dir: str = "./saved_models",
    monitor_metric: str = "val_loss",
    patience: int = 10,
) -> list:
    """
    Utility helper to get standard production callbacks for PyTorch Lightning trainer.
    """
    if not LIGHTNING_AVAILABLE:
        return []

    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="best_model-{epoch:02d}-{" + monitor_metric + ":.4f}",
        monitor=monitor_metric,
        mode="min" if "loss" in monitor_metric else "max",
        save_top_k=3,
        save_last=True,
    )

    early_stop_cb = EarlyStopping(
        monitor=monitor_metric,
        patience=patience,
        mode="min" if "loss" in monitor_metric else "max",
        verbose=True,
    )

    prediction_cb = MedicalPredictionLogger()
    return [checkpoint_cb, early_stop_cb, prediction_cb]
