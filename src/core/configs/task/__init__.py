from .base import TaskConfig
from .classification import ClassificationTaskConfig
from .segmentation import SegmentationTaskConfig
from .diffusion import DiffusionTaskConfig

__all__ = [
    "ClassificationTaskConfig",
    "SegmentationTaskConfig",
    "TaskConfig",
    "DiffusionTaskConfig",
]
