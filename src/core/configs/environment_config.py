from dataclasses import dataclass, field
from typing import Any

@dataclass
class EnvironmentConfig:
    batch_size: int
    epochs: int
    device: str
    output_dir: str
    task: dict[str, Any]
    dataset: dict[str, Any]
    model: dict[str, Any]
    optimizer: dict[str, Any]
    scheduler: dict[str, Any] | None = None
    callbacks: dict[str, Any] = field(default_factory=dict)
    visualizers: dict[str, Any] = field(default_factory=dict)