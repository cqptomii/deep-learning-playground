from dataclasses import fields, is_dataclass
from pydantic import BaseModel, ValidationError


def copy_config(config: dict) -> dict:
    """Return a shallow copy of a configuration dictionary.

    Args:
        config (dict): Configuration received from a YAML file or a caller.

    Returns:
        dict: A copy that can be modified without changing the original.

    Raises:
        TypeError: If ``config`` is not a dictionary.
    """
    if not isinstance(config, dict):
        raise TypeError(
            "Configuration must be a dictionary. "
            f"Got {type(config).__name__}."
        )
    return dict(config)


def pop_required(config: dict, key: str) -> str:
    """Remove a required non-empty string key from a copied configuration.

    Args:
        config (dict): Configuration copy. The key is removed from this dictionary.
        key (str): Name of the required field, usually ``name`` or ``type``.

    Returns:
        str: The stripped value of the key.

    Raises:
        ValueError: If the key is missing or its value is not a non-empty string.
    """
    if key not in config:
        raise ValueError(
            f"Missing {key}. The configuration must contain a '{key}' key."
        )
    value = config.pop(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string.")
    return value.strip()


def load_config(config_class, values: dict):
    """Instantiate a configuration and reject unknown parameters.

    Args:
        config_class: Dataclass or Pydantic model used to validate the parameters.
        values (dict): Parameters remaining after the registry key has been read.

    Returns:
        The configuration instance produced by ``config_class``.

    Raises:
        TypeError: If ``config_class`` is neither a dataclass nor a Pydantic model.
        ValueError: If a parameter is unknown or the configuration cannot be constructed.
    """
    if isinstance(config_class, type) and issubclass(config_class, BaseModel):
        try:
            return config_class(**values)
        except ValidationError as error:
            raise ValueError(
                f"Invalid configuration for {config_class.__name__}: {error}"
            ) from error

    if not is_dataclass(config_class):
        raise TypeError(f"{config_class!r} is not a dataclass or a Pydantic model.")

    ## Reject unknown parameters for dataclasses
    known = {item.name for item in fields(config_class)}
    unknown = sorted(name for name in values if name not in known)
    if unknown:
        names = ", ".join(unknown)
        raise ValueError(
            f"Unknown parameters for {config_class.__name__}: {names}."
        )

    ## Construct the dataclass and reject invalid parameters
    try:
        return config_class(**values)
    except TypeError as error:
        raise ValueError(
            f"Invalid configuration for {config_class.__name__}: {error}"
        ) from error


def parameters_from_config(config, exclude: set[str] | None = None) -> dict:
    """Read the fields of a validated configuration.

    Args:
        config: Configuration instance produced by ``load_config``.
        exclude (set[str] | None): Field names that must not be passed to the
            constructor, such as the registry key ``name``.

    Returns:
        dict: Field names mapped to their values.
    """
    excluded = exclude or set()
    if isinstance(config, BaseModel):
        values = config.model_dump()
    else:
        values = {item.name: getattr(config, item.name) for item in fields(config)}
    return {
        name: value
        for name, value in values.items()
        if name not in excluded
    }