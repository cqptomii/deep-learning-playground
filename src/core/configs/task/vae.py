from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class VAETaskConfig(TaskConfig):
    type: str = "vae"
    loss_fn: str = "mse"
    class_conditioned: bool = False
    beta_kl: float = 1.0
