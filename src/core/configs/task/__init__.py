from .base import TaskConfig
from .classification import ClassificationTaskConfig
from .segmentation import SegmentationTaskConfig
from .diffusion import DiffusionTaskConfig
from .vae import VAETaskConfig
from .gan import GANTaskConfig

__all__ = [
    "ClassificationTaskConfig",
    "GANTaskConfig",
    "SegmentationTaskConfig",
    "TaskConfig",
    "DiffusionTaskConfig",
    "VAETaskConfig",
]
