from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelWeightsConfig:
    name: str = ""
    weight_path: str | None = None


@dataclass
class ModelConfig:
    name: str
    type: str = "torchvision"
    use_pretrained: bool = False
    weights: ModelWeightsConfig | dict[str, Any] = field(default_factory=ModelWeightsConfig)
    num_classes: int | None = None
    config_path: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.weights, dict):
            self.weights = ModelWeightsConfig(**self.weights)
