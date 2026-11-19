from .base import TaskConfig
from .classification import ClassificationTaskConfig
from .segmentation import SegmentationTaskConfig

__all__ = [
    "ClassificationTaskConfig",
    "SegmentationTaskConfig",
    "TaskConfig"
]
