from typing import Any
from pydantic import ValidationError

from .dataset_registry import DatasetRegistry
from .register_datasets import register_builtin_datasets

class DatasetBuilder:
    """Build a registered dataset from a configuration dictionary.

    The builder copies the dictionary, reads the ``type`` key, validates the
    remaining parameters with the registered Pydantic model, and calls the
    registered factory. It has no branch dedicated to a concrete dataset.
    """

    @classmethod
    def build(cls, config: dict) -> Any:
        """Build a dataset from a configuration dictionary.

        Args:
            config: Mapping that includes a ``type`` key and the parameters
                expected by that dataset's configuration model.

        Returns:
            The dataset instance produced by the registered factory.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the type is missing, unknown, or the parameters
                are missing, unknown, or invalid.
        """

        ## Build the registered datasets into the registry
        register_builtin_datasets()

        ## Validate the configuration dictionary
        if not isinstance(config, dict):
            raise TypeError(
                "Dataset configuration must be a dictionary. "
                f"Got {type(config).__name__}."
            )

        ## Check that the type is present and valid, and that the parameters are valid
        config = config.copy()
        if "type" not in config:
            raise ValueError(
                "Missing dataset type. The configuration must contain a 'type' key."
            )

        dataset_type = config.pop("type")
        if not isinstance(dataset_type, str) or not dataset_type.strip():
            raise ValueError("Dataset type must be a non-empty string.")

        ## Check that the dataset type is registered and validate the parameters
        registration = DatasetRegistry.get(dataset_type)
        parameter_names = set(registration.config_class.model_fields)
        unknown_parameters = sorted(
            name for name in config if name not in parameter_names
        )
        if unknown_parameters:
            names = ", ".join(str(name) for name in unknown_parameters)
            raise ValueError(
                f"Unknown parameters for dataset type '{dataset_type}': {names}."
            )

        try:
            dataset_config = registration.config_class(**config)
        except (TypeError, ValidationError) as error:
            raise ValueError(
                f"Invalid configuration for dataset type '{dataset_type}': {error}"
            ) from error

        return registration.factory(dataset_config)
