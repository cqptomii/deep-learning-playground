from dataclasses import dataclass

from .base import DatasetConfig


@dataclass
class TorchDatasetConfig(DatasetConfig):
    type: str = "torch_dataset"
    download: bool = False
