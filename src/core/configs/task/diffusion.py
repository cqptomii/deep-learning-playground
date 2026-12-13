from dataclasses import dataclass, field

from .base import TaskConfig


@dataclass
class DiffusionTaskConfig(TaskConfig):
    type: str = "diffusion"
    process: dict = field(kw_only=True)
    class_conditioned: bool = False
    lambda_vlb: float = 0.001
