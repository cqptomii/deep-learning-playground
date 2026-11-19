from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskConfig:
    """Common configuration shared by all tasks."""

    type: str
    loss_fn: str = "cross_entropy"
    metrics: dict[str, Any] = field(default_factory=dict)
    train_metrics: list[Any] = field(default_factory=list)
    test_metrics: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not isinstance(self.metrics, dict):
            raise ValueError(
                "metrics must be a dictionary with 'train' and 'test' lists."
            )
        if "train" in self.metrics:
            self.train_metrics = list(self.metrics["train"])
        if "test" in self.metrics:
            self.test_metrics = list(self.metrics["test"])