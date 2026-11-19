from dataclasses import dataclass, field
from typing import Any

from .base import ModelConfig


@dataclass
class CustomModelConfig(ModelConfig):
    type: str = "custom"
    parameters: dict[str, Any] = field(default_factory=dict)
