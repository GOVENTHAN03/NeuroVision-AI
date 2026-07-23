from typing import Any, Dict, Optional
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

try:
    import pytorch_lightning as pl
    LIGHTNING_AVAILABLE = True
    ParentModule = pl.LightningModule
except ImportError:
    LIGHTNING_AVAILABLE = False
    ParentModule = nn.Module
    logger.warning("pytorch_lightning not installed. BaseMedicalModel inheriting from nn.Module.")


class BaseMedicalModel(ParentModule):
    """
    Base PyTorch Lightning / Module for all medical AI tasks.
    Provides standardized training, validation, and testing steps.
    """
    def __init__(
        self,
        network: nn.Module,
        loss_fn: nn.Module,
        optimizer_config: Dict[str, Any],
        metrics: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        self.network = network
        self.loss_fn = loss_fn
        self.optimizer_config = optimizer_config
        self.metrics = metrics or {}

        if LIGHTNING_AVAILABLE and hasattr(self, "save_hyperparameters"):
            self.save_hyperparameters(ignore=['network', 'loss_fn'])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        if LIGHTNING_AVAILABLE and hasattr(self, "log"):
            self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        if LIGHTNING_AVAILABLE and hasattr(self, "log"):
            self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

    def test_step(self, batch: Any, batch_idx: int) -> None:
        x, y = batch
        logits = self(x)
        loss = self.loss_fn(logits, y)
        if LIGHTNING_AVAILABLE and hasattr(self, "log"):
            self.log("test_loss", loss, on_step=False, on_epoch=True)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer_name = self.optimizer_config.get("optimizer", "adamw").lower()
        lr = self.optimizer_config.get("learning_rate", 1e-4)
        weight_decay = self.optimizer_config.get("weight_decay", 1e-5)

        if optimizer_name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "adamw":
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=weight_decay)
        elif optimizer_name == "sgd":
            optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        return {"optimizer": optimizer}
