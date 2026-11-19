from dataclasses import dataclass

from .base import DatasetConfig


@dataclass
class ImageDatasetConfig(DatasetConfig):
    type: str = "image"
