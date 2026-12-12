from .base import TaskConfig
from .classification import ClassificationTaskConfig
from .segmentation import SegmentationTaskConfig
from .diffusion import DiffusionTaskConfig
from .vae import VAETaskConfig

__all__ = [
    "ClassificationTaskConfig",
    "SegmentationTaskConfig",
    "TaskConfig",
    "DiffusionTaskConfig",
    "VAETaskConfig",
]
