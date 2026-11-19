from typing import Any, Callable

from torch import nn

from ..config_loading import copy_config, load_config, pop_required


MODEL_REGISTRY: dict[str, tuple[Callable[..., nn.Module] | None, dict]] = {
    "resnet18": (None, {})
}


class ModelRegistry:
    """Registry of model sources addressed by the ``type`` key.

    ``torchvision`` and ``custom`` are the public sources. ``ModelZoo`` remains
    the factory used by the torchvision registration.
    """

    _registry: dict[str, dict[str, Any]] = {}

    @classmethod
    def register(cls, model_type: str, config_class, factory) -> None:
        """Register the dataclass and factory for one model source.

        Args:
            model_type (str): Source name, for example ``torchvision`` or ``custom``.
            config_class: Dataclass describing the model parameters.
            factory: Callable that receives the validated configuration and returns a module.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the type is empty or already registered.
        """
        key = cls._normalize(model_type)
        if key in cls._registry:
            raise ValueError(f"Model type '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = {
            "config": config_class,
            "factory": factory,
        }

    @classmethod
    def build(cls, config: dict) -> nn.Module:
        """Build a model from a configuration dictionary.

        Args:
            config (dict): Model configuration. ``type`` selects the source
                and ``name`` selects the architecture.

        Returns:
            torch.nn.Module: The constructed model.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the type is missing, unknown, or a parameter is invalid.
        """
        config = copy_config(config)
        model_type = pop_required(config, "type")
        entry = cls._entry(model_type)
        loaded = load_config(
            entry["config"],
            {"type": model_type.lower(), **config},
        )
        return entry["factory"](loaded)

    @classmethod
    def contains(cls, model_type: str) -> bool:
        """Return whether a model source is registered.

        Args:
            model_type (str): Source name. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the source is registered.
        """
        if not isinstance(model_type, str):
            return False
        return model_type.strip().lower() in cls._registry

    @classmethod
    def _entry(cls, model_type: str) -> dict:
        entry = cls._registry.get(model_type.lower())
        if entry is None:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown model type: '{model_type}'. "
                f"Registered model types: {available}."
            )
        return entry

    @staticmethod
    def _normalize(model_type: str) -> str:
        if not isinstance(model_type, str) or not model_type.strip():
            raise ValueError("Model type must be a non-empty string.")
        return model_type.strip().lower()
