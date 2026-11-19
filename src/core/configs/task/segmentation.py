from dataclasses import dataclass

from .base import TaskConfig


@dataclass
class SegmentationTaskConfig(TaskConfig):
    type: str = "segmentation"