from dataclasses import dataclass, field
from typing import Any

@dataclass
class EnvironmentConfig:
    """ Configuration class for the experiment environment. It holds all the necessary parameters and settings required to set up and run an experiment."""
    output_dir: str
    data_augmentation: dict[str, Any]
    task: dict[str, Any]
    dataset: dict[str, Any]
    model: dict[str, Any]
    optimizer: dict[str, Any]
    scheduler: dict[str, Any] | None = None
    callbacks: dict[str, Any] = field(default_factory=dict)
    visualizers: dict[str, Any] = field(default_factory=dict)
    postprocess: dict[str, Any] = field(default_factory=dict)
    batch_size: int = 32
    epochs: int = 10
    device: str = "cuda"  # or "cpu"
    use_grad_clip: bool = False
    num_workers: int = 4