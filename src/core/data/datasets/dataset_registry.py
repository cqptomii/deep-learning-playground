from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from ...configs.dataset.build import DatasetConfig


@dataclass(frozen=True)
class DatasetRegistration:
    """A dataset type stored in the registry.

    The registry keeps the configuration class and the factory. It does not
    build dataset instances.
    """

    config_class: type[DatasetConfig]
    factory: Callable[..., Any]


class DatasetRegistry:
    """Registry of dataset configuration classes and their factories."""

    _registry: dict[str, DatasetRegistration] = {}

    @classmethod
    def register(
        cls,
        name: str,
        config_class: type[DatasetConfig],
        factory: Callable[..., Any],
    ) -> None:
        """Register a dataset type.

        Args:
            name: Public dataset type. Stored in lowercase.
            config_class: Pydantic model used to validate the dataset parameters.
            factory: Callable that receives the configuration and returns a dataset.

        Raises:
            TypeError: If the configuration class or the factory is invalid.
            ValueError: If the name is empty or already registered.
        """
        ## Normalize the name and check that it is not already registered
        key = cls._normalize_name(name)
        if key in cls._registry:
            raise ValueError(f"Dataset type '{key}' is already registered.")

        ## Validate the configuration class and the factory
        if not isinstance(config_class, type) or not issubclass(config_class, BaseModel):
            raise TypeError(
                "config_class must be a Pydantic model. "
                f"Got {config_class!r}."
            )
        if not issubclass(config_class, DatasetConfig):
            raise TypeError(
                "config_class must inherit from DatasetConfig. "
                f"Got {config_class.__name__}."
            )
        if not callable(factory):
            raise TypeError(
                "factory must be callable. "
                f"Got {type(factory).__name__}."
            )

        ## Register the dataset
        cls._registry[key] = DatasetRegistration(
            config_class=config_class,
            factory=factory,
        )

    @classmethod
    def get(cls, name: str) -> DatasetRegistration:
        """Return the registration for a dataset type.

        Raises:
            ValueError: If the dataset type is not registered.
        """
        key = cls._normalize_name(name)
        try:
            return cls._registry[key]
        except KeyError as error:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown dataset type: '{name}'. Registered types: {available}."
            ) from error

    @classmethod
    def contains(cls, name: str) -> bool:
        """Function that return whether if the registry contain the specified dataset or not

        Args:
            name (str): The dataset name to check the presence

        Returns:
            bool: True(The dataset is present), False else
        """
        if not isinstance(name, str):
            return False
        return name.strip().lower() in cls._registry

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Static function to normalize the name of the dataset to avoid redundant names

        Args:
            name (str): The dataset name to normalize

        Raises:
            TypeError: The dataset name is not a string.
            ValueError: The dataset name is empty.

        Returns:
            str: The normalized dataset name.
        """
        if not isinstance(name, str):
            raise TypeError(
                f"Dataset name must be a string. Got {type(name).__name__}."
            )
        
        
        key = name.strip().lower()
        if not key:
            raise ValueError("Dataset name must be a non-empty string.")
        
        return key
