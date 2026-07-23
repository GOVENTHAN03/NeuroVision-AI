from typing import Sequence, Tuple, Union, Any, List
import logging

logger = logging.getLogger(__name__)

try:
    import monai.transforms as mt
    MONAI_TRANSFORMS_AVAILABLE = True
except ImportError:
    MONAI_TRANSFORMS_AVAILABLE = False
    logger.warning("monai.transforms not installed. Using fallback composition transforms.")


class FallbackCompose:
    def __init__(self, transforms: List[Any]):
        self.transforms = transforms

    def __call__(self, data: Any) -> Any:
        return data


class TransformFactory:
    """
    Factory for creating MONAI transform pipelines for various medical imaging tasks.
    """

    @staticmethod
    def get_classification_transforms(
        spatial_size: Union[Sequence[int], int],
        is_training: bool = True,
        modality: str = "xray"
    ) -> Any:
        """
        Get transforms for 2D classification (e.g., Chest X-ray).
        """
        if MONAI_TRANSFORMS_AVAILABLE:
            transforms = [
                mt.LoadImaged(keys=["image"]),
                mt.EnsureChannelFirstd(keys=["image"]),
                mt.Resized(keys=["image"], spatial_size=spatial_size, mode="bilinear"),
            ]

            if modality.lower() == "xray":
                transforms.append(mt.ScaleIntensityd(keys=["image"]))
            elif modality.lower() == "ct":
                transforms.append(mt.NormalizeIntensityd(keys=["image"]))

            if is_training:
                transforms.extend([
                    mt.RandFlipd(keys=["image"], prob=0.5, spatial_axis=0),
                    mt.RandAffined(
                        keys=["image"],
                        prob=0.5,
                        rotate_range=(0.1, 0.1),
                        scale_range=(0.1, 0.1),
                        mode="bilinear"
                    )
                ])

            transforms.append(mt.ToTensord(keys=["image", "label"]))
            return mt.Compose(transforms)

        return FallbackCompose([])

    @staticmethod
    def get_3d_segmentation_transforms(
        spatial_size: Union[Sequence[int], int],
        is_training: bool = True,
        modality: str = "ct"
    ) -> Any:
        """
        Get transforms for 3D segmentation (e.g., Brain MRI, Abdominal CT).
        """
        if MONAI_TRANSFORMS_AVAILABLE:
            transforms = [
                mt.LoadImaged(keys=["image", "label"]),
                mt.EnsureChannelFirstd(keys=["image", "label"]),
                mt.Orientationd(keys=["image", "label"], axcodes="RAS"),
                mt.Spacingd(keys=["image", "label"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear", "nearest")),
            ]

            if modality.lower() == "ct":
                transforms.append(
                    mt.ScaleIntensityRanged(
                        keys=["image"], a_min=-175, a_max=250, b_min=0.0, b_max=1.0, clip=True
                    )
                )
            elif modality.lower() == "mri":
                transforms.append(mt.NormalizeIntensityd(keys=["image"], nonzero=True, channel_wise=True))

            if is_training:
                transforms.extend([
                    mt.RandCropByPosNegLabeld(
                        keys=["image", "label"],
                        label_key="label",
                        spatial_size=spatial_size,
                        pos=1,
                        neg=1,
                        num_samples=4,
                        image_key="image",
                        image_threshold=0,
                    ),
                    mt.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
                    mt.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),
                    mt.RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=2),
                ])
            else:
                transforms.append(mt.CenterSpatialCropd(keys=["image", "label"], roi_size=spatial_size))

            transforms.append(mt.ToTensord(keys=["image", "label"]))
            return mt.Compose(transforms)

        return FallbackCompose([])
