from dataclasses import dataclass

from .base import DatasetConfig


@dataclass
class SegmentationDataConfig(DatasetConfig):
    """Training-pipeline configuration for a segmentation datamodule.

    This describes batch size, splits and folder names. The dataset instance
    itself is built from ``core.configs.dataset.build.SegmentationDatasetConfig``.
    """

    type: str = "segmentation"
    annotation_type: str = "semantic"
    annotation_format: str = "indexed_mask"
    image_dir: str = "images"
    mask_dir: str = "masks"
    color_to_id: dict | None = None
