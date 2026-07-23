from typing import Optional
import pytorch_lightning as pl
from torch.utils.data import DataLoader, Dataset

class BaseDataModule(pl.LightningDataModule):
    """
    Base PyTorch Lightning DataModule for medical imaging datasets.
    Handles data preparation, setup, and dataloader instantiation.
    """
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 16,
        num_workers: int = 4,
        pin_memory: bool = True
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        
        self.train_dataset: Optional[Dataset] = None
        self.val_dataset: Optional[Dataset] = None
        self.test_dataset: Optional[Dataset] = None

    def prepare_data(self) -> None:
        """
        Download or prepare data. Called on only one GPU/machine.
        """
        pass

    def setup(self, stage: Optional[str] = None) -> None:
        """
        Load datasets. Set self.train_dataset, self.val_dataset, self.test_dataset here.
        """
        raise NotImplementedError("Subclasses must implement setup()")

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            raise ValueError("train_dataset is not initialized. Check setup().")
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            raise ValueError("val_dataset is not initialized. Check setup().")
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )

    def test_dataloader(self) -> DataLoader:
        if self.test_dataset is None:
            raise ValueError("test_dataset is not initialized. Check setup().")
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
        )
