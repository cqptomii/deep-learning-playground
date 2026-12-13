from torch import nn
from .losses import CrossDiceLoss


class LossRegistry:
    """Registry of loss functions addressed by name."""

    _registry = {}

    @classmethod
    def register(cls, name: str, factory) -> None:
        """Register a callable that returns a loss module.

        Args:
            name (str): Loss name. Stored in lowercase.
            factory: Callable called without arguments to create the loss.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Loss '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = factory

    @classmethod
    def build(cls, name: str):
        """Build a loss from its registered name.

        Args:
            name (str): Loss name, for example ``cross_entropy``.

        Returns:
            torch.nn.Module: A new loss instance.

        Raises:
            ValueError: If the name is empty or unknown.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Loss name must be a non-empty string.")
        key = name.strip().lower()
        factory = cls._registry.get(key)
        if factory is None:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown loss '{name}'. Registered losses: {available}."
            )
        return factory()

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Loss name must be a non-empty string.")
        return name.strip().lower()


def get_loss_fn(loss_fn: str):
    """Build a loss from its name.

    Args:
        loss_fn (str): Registered loss name.

    Returns:
        torch.nn.Module: A new loss instance.
    """
    return LossRegistry.build(loss_fn)


LossRegistry.register("cross_entropy", nn.CrossEntropyLoss)
LossRegistry.register("smooth_l1", nn.SmoothL1Loss)
LossRegistry.register("mse", nn.MSELoss)
LossRegistry.register("cross_dice", CrossDiceLoss)
LossRegistry.register("bce_logits", nn.BCEWithLogitsLoss)
LossRegistry.register("bce", nn.BCELoss)
