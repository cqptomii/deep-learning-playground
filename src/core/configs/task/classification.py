from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class ClassificationTaskConfig(TaskConfig):
    type: str = "classification"
