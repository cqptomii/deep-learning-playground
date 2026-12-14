from ..configs import (
    DiffusionExampleConfig,
    EarlyStoppingConfig,
    MaskExampleConfig,
    MetricLoggerConfig,
    ModelCheckpointConfig,
    ProgressCallbackConfig,
    GenerativeExampleConfig,
    VisualizationCallbackConfig,
)


from .base_callback import BaseCallback
from .callback_registry import CallbackRegistry
from .early_stopping import EarlyStopping
from .examples.diffusion_examples import DiffusionExampleCallback
from .examples.mask_examples import MaskExampleCallback
from .examples.generative_examples import GenerativeExampleCallback
from .metric_logger import MetricLogger
from .model_checkpoint import ModelCheckpoint
from .progress_callback import ProgressCallback
from .visualization_callback import VisualizationCallback


def __init_callbacks():
    """Initialize the callback registry with the available callbacks."""
    CallbackRegistry.register(
        "diffusion_examples", DiffusionExampleCallback, DiffusionExampleConfig
    )
    CallbackRegistry.register("early_stopping", EarlyStopping, EarlyStoppingConfig)
    CallbackRegistry.register("mask_examples", MaskExampleCallback, MaskExampleConfig)
    CallbackRegistry.register(
        "vae_examples", GenerativeExampleCallback, GenerativeExampleConfig
    )
    CallbackRegistry.register(
        "gan_examples", GenerativeExampleCallback, GenerativeExampleConfig
    )
    CallbackRegistry.register("metric_logger", MetricLogger, MetricLoggerConfig)
    CallbackRegistry.register(
        "model_checkpoint", ModelCheckpoint, ModelCheckpointConfig
    )
    CallbackRegistry.register(
        "progress_callback", ProgressCallback, ProgressCallbackConfig
    )
    CallbackRegistry.register(
        "visualization_callback",
        VisualizationCallback,
        VisualizationCallbackConfig,
    )


__init_callbacks()


def get_callback(name: str, **config):
    """Build one callback from its name and parameters.

    Args:
        name (str): Registered callback name.
        **config: Parameters accepted by the callback configuration.

    Returns:
        The callback produced by ``CallbackRegistry.build``.
    """
    return CallbackRegistry.build({"name": name, **config})


__version__ = "1.0.0"

__all__ = [
    "BaseCallback",
    "CallbackRegistry",
    "get_callback",
    "DiffusionExampleCallback",
    "EarlyStopping",
    "GenerativeExampleCallback",
    "MaskExampleCallback",
    "MetricLogger",
    "ModelCheckpoint",
    "ProgressCallback",
    "VisualizationCallback",
    "VAEExampleCallback",
]
