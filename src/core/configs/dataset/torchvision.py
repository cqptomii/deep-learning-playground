from dataclasses import dataclass

from .base import DatasetConfig


@dataclass
class TorchvisionDatasetConfig(DatasetConfig):
    type: str = "torch_vision"
    download: bool = False
    validation_ratio: tuple[float, float] = (0.7, 0.15)
