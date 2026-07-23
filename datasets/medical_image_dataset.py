from typing import Any, Callable, Dict, List, Optional
import torch
import logging

logger = logging.getLogger(__name__)

try:
    from monai.data import Dataset, CacheDataset
    MONAI_DATA_AVAILABLE = True
except ImportError:
    MONAI_DATA_AVAILABLE = False
    from torch.utils.data import Dataset
    CacheDataset = Dataset
    logger.warning("monai.data not installed. Using PyTorch Dataset fallback.")


class MedicalImageDataset:
    """
    Factory for creating MONAI Datasets for Medical AI Tasks.
    Supports both standard Dataset and CacheDataset for accelerated training.
    """

    @staticmethod
    def create_dataset(
        data: List[Dict[str, Any]],
        transform: Optional[Callable] = None,
        cache_rate: float = 0.0,
        num_workers: int = 4,
    ) -> Any:
        if MONAI_DATA_AVAILABLE and cache_rate > 0.0:
            logger.info(f"Creating CacheDataset with cache_rate={cache_rate}")
            return CacheDataset(
                data=data,
                transform=transform,
                cache_rate=cache_rate,
                num_workers=num_workers
            )
        elif MONAI_DATA_AVAILABLE:
            logger.info("Creating standard MONAI Dataset (no cache)")
            return Dataset(data=data, transform=transform)
        else:
            return Dataset()

    @staticmethod
    def prepare_data_dicts(
        image_paths: List[str],
        labels: Optional[List[Any]] = None,
        segmentation_paths: Optional[List[str]] = None
    ) -> List[Dict[str, Any]]:
        if labels is not None and len(image_paths) != len(labels):
            raise ValueError("Length of image_paths and labels must match.")

        if segmentation_paths is not None and len(image_paths) != len(segmentation_paths):
            raise ValueError("Length of image_paths and segmentation_paths must match.")

        data_dicts = []
        for i, img_path in enumerate(image_paths):
            d = {"image": img_path}
            if labels is not None:
                d["label"] = labels[i]
            if segmentation_paths is not None:
                d["label"] = segmentation_paths[i]
            data_dicts.append(d)

        return data_dicts
