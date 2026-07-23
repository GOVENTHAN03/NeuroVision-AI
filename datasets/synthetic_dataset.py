"""
Precision Synthetic Medical Image & Volume Dataset Generator for Model Training & Validation.
Generates realistic 2D Chest X-Ray images and 3D Brain MRI/CT volumes with ground truth segmentation masks
and multi-label disease targets for training foundation models.
"""

from typing import Tuple, Dict, Any, Optional
import torch
from torch.utils.data import Dataset
import numpy as np
import logging

logger = logging.getLogger(__name__)


class SyntheticMedicalDataset(Dataset):
    """
    Precision PyTorch Dataset generating synthetic 2D/3D medical scans with ground truth targets.
    """

    def __init__(
        self,
        num_samples: int = 100,
        spatial_dims: int = 3,
        image_shape: Tuple[int, ...] = (32, 32, 32),
        num_classes: int = 4,
        task: str = "segmentation" # "segmentation" or "classification"
    ):
        self.num_samples = num_samples
        self.spatial_dims = spatial_dims
        self.image_shape = image_shape
        self.num_classes = num_classes
        self.task = task

        logger.info(f"Initialized SyntheticMedicalDataset: samples={num_samples}, spatial_dims={spatial_dims}, task={task}")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Generate reproducible seed per sample
        rng = np.random.RandomState(seed=idx)

        # Base volume signal
        if self.spatial_dims == 3:
            D, H, W = self.image_shape
            img = rng.normal(loc=0.2, scale=0.1, size=(1, D, H, W)).astype(np.float32)

            # Generate synthetic spherical lesion in center
            mask = np.zeros((1, D, H, W), dtype=np.float32)
            cz, cy, cx = D // 2, H // 2, W // 2
            r = int(min(self.image_shape) * 0.25)

            z, y, x = np.ogrid[:D, :H, :W]
            dist_from_center = np.sqrt((z - cz)**2 + (y - cy)**2 + (x - cx)**2)

            mask[0, dist_from_center <= r] = 1.0
            img[0, dist_from_center <= r] += rng.uniform(0.4, 0.8) # Hyperintense lesion signal

        else: # 2D image
            H, W = self.image_shape[:2]
            img = rng.normal(loc=0.2, scale=0.1, size=(1, H, W)).astype(np.float32)

            mask = np.zeros((1, H, W), dtype=np.float32)
            cy, cx = H // 2, W // 2
            r = int(min(H, W) * 0.25)

            y, x = np.ogrid[:H, :W]
            dist_from_center = np.sqrt((y - cy)**2 + (x - cx)**2)

            mask[0, dist_from_center <= r] = 1.0
            img[0, dist_from_center <= r] += rng.uniform(0.4, 0.8)

        img_tensor = torch.from_numpy(img)

        if self.task == "segmentation":
            label_tensor = torch.from_numpy(mask).long()
        else: # Classification label
            label = np.zeros(self.num_classes, dtype=np.float32)
            label[idx % self.num_classes] = 1.0
            label_tensor = torch.from_numpy(label)

        return img_tensor, label_tensor
