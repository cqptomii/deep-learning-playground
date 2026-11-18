from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskConfig:
    """Common configuration shared by all tasks."""

    type: str
    train_metrics: list[Any] = field(default_factory=list)
    test_metrics: list[Any] = field(default_factory=list)
    loss_fn: str = "cross_entropy"