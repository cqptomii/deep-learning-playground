from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class DiffusionTaskConfig(TaskConfig):
    type: str = "diffusion"