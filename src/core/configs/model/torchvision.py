from dataclasses import dataclass

from .base import ModelConfig


@dataclass
class TorchvisionModelConfig(ModelConfig):
    type: str = "torchvision"
