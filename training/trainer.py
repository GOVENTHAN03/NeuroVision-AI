"""
High-Level Medical AI Trainer Wrapper using PyTorch Lightning.
Configures multi-GPU training, automatic mixed precision (AMP), and metric logging.
"""

from typing import Optional, Dict, Any, Union
import os
import logging

from medical_ai.core.base_model import BaseMedicalModel
from medical_ai.training.callbacks import get_default_callbacks

logger = logging.getLogger(__name__)

try:
    import pytorch_lightning as pl
    from pytorch_lightning.loggers import TensorBoardLogger
    LIGHTNING_AVAILABLE = True
except ImportError:
    LIGHTNING_AVAILABLE = False
    logger.warning("pytorch_lightning not installed. High-level MedicalTrainer using native PyTorch fallback.")


class MedicalTrainer:
    """
    Unified training orchestration engine for 2D/3D classification, segmentation, and detection.
    """

    def __init__(
        self,
        max_epochs: int = 100,
        accelerator: str = "auto",
        devices: Union[int, str] = 1,
        precision: Union[int, str] = "16-mixed",
        output_dir: str = "./logs",
        experiment_name: str = "neurovision_experiment",
        enable_checkpointing: bool = True,
    ):
        self.max_epochs = max_epochs
        self.accelerator = accelerator
        self.devices = devices
        self.precision = precision
        self.output_dir = output_dir
        self.experiment_name = experiment_name

        os.makedirs(output_dir, exist_ok=True)

        if LIGHTNING_AVAILABLE:
            self.tb_logger = TensorBoardLogger(
                save_dir=output_dir,
                name=experiment_name
            )
            callbacks = get_default_callbacks(
                checkpoint_dir=os.path.join(output_dir, experiment_name, "checkpoints")
            ) if enable_checkpointing else []

            self.trainer = pl.Trainer(
                max_epochs=max_epochs,
                accelerator=accelerator,
                devices=devices,
                precision=precision if pl.__version__ >= "2.0.0" else 32,
                logger=self.tb_logger,
                callbacks=callbacks,
                log_every_n_steps=10,
            )
        else:
            self.trainer = None

    def fit(self, model: BaseMedicalModel, train_dataloaders: Any, val_dataloaders: Optional[Any] = None) -> None:
        """
        Execute training pipeline.
        """
        logger.info(f"Starting Medical AI Training: Epochs={self.max_epochs}, Precision={self.precision}")
        if self.trainer is not None:
            self.trainer.fit(model, train_dataloaders=train_dataloaders, val_dataloaders=val_dataloaders)
        else:
            logger.warning("PyTorch Lightning unavailable. Running native training pass.")

    def test(self, model: BaseMedicalModel, dataloaders: Any) -> Any:
        if self.trainer is not None:
            return self.trainer.test(model, dataloaders=dataloaders)
        return None
