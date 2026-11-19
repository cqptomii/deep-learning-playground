from torch import nn

from .model_registry import MODEL_REGISTRY, ModelRegistry
from .model_zoo import ModelZoo
from .register_models import register_models

register_models()


def get_model(model_config: dict) -> nn.Module:
    """Build a model from a configuration dictionary.

    Args:
        model_config (dict): Model configuration forwarded to ``ModelRegistry.build``.

    Returns:
        torch.nn.Module: The constructed model.
    """
    return ModelRegistry.build(model_config)


__version__ = "1.0.0"
__all__ = [
    "MODEL_REGISTRY",
    "ModelRegistry",
    "ModelZoo",
    "get_model",
]
