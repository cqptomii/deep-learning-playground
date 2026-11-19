from dataclasses import dataclass, field
from typing import Any

from .base import ModelConfig


@dataclass
class UNetModelConfig(ModelConfig):
    name: str = "unet"
    type: str = "custom"
    num_classes: int = 1
    use_skip_connections: bool = True
    encoder: dict[str, Any] = field(default_factory=dict)
    decoder: dict[str, Any] = field(default_factory=dict)
