from torchvision.datasets import ImageFolder

from ...configs.dataset.build import ImageDatasetConfig, SegmentationDatasetConfig
from .dataset_registry import DatasetRegistry
from .vision.segmentation_dataset import SegmentationDataset

_BUILTINS_REGISTERED = False


def build_image_dataset(config: ImageDatasetConfig) -> ImageFolder:
    """Build an image-folder classification dataset.

    Args:
        config (ImageDatasetConfig): Validated configuration. ``root`` is the folder.

    Returns:
        torchvision.datasets.ImageFolder: Dataset whose classes are the subfolders.
    """
    return ImageFolder(root=config.root)


def build_segmentation_dataset(config: SegmentationDatasetConfig) -> SegmentationDataset:
    """Build a segmentation dataset from its validated configuration.

    ``annotation_format`` is validated by the configuration and is not passed
    to the dataset. The mask loader infers indexed and RGB masks from the file.

    Args:
        config (SegmentationDatasetConfig): Validated segmentation configuration.

    Returns:
        SegmentationDataset: Dataset of image and mask pairs.
    """
    return SegmentationDataset(
        root=config.root,
        annotation_type=config.annotation_type,
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        color_to_id=config.color_to_id,
    )


def register_builtin_datasets() -> None:
    """Register the ``image`` and ``segmentation`` dataset types.

    A second call does nothing.
    """
    global _BUILTINS_REGISTERED
    if _BUILTINS_REGISTERED:
        return

    DatasetRegistry.register(
        "image",
        ImageDatasetConfig,
        build_image_dataset,
    )
    DatasetRegistry.register(
        "segmentation",
        SegmentationDatasetConfig,
        build_segmentation_dataset,
    )
    _BUILTINS_REGISTERED = True
