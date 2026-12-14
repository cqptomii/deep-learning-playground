from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class GANTaskConfig(TaskConfig):
    type: str = "gan"
    loss_fn: str = "bce_logits"
    class_conditioned: bool = False
    ## Dataset normalization, undone so that real images lie in [-1, 1] like the generator output
    mean: list[float] | None = None
    std: list[float] | None = None
