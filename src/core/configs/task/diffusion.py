from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class DiffusionTaskConfig(TaskConfig):
    process: dict
    type: str = "diffusion"
    