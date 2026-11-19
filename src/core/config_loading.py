from dataclasses import fields, is_dataclass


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
    """Instantiate a configuration dataclass and reject unknown parameters.

    Args:
        config_class: Dataclass used to validate the parameters.
        values (dict): Parameters remaining after the registry key has been read.

    Returns:
        The configuration instance produced by ``config_class``.

    Raises:
        TypeError: If ``config_class`` is not a dataclass.
        ValueError: If a parameter is unknown or the dataclass cannot be constructed.
    """
    if not is_dataclass(config_class):
        raise TypeError(f"{config_class!r} is not a dataclass.")

    known = {item.name for item in fields(config_class)}
    unknown = sorted(name for name in values if name not in known)
    if unknown:
        names = ", ".join(unknown)
        raise ValueError(
            f"Unknown parameters for {config_class.__name__}: {names}."
        )

    try:
        return config_class(**values)
    except TypeError as error:
        raise ValueError(
            f"Invalid configuration for {config_class.__name__}: {error}"
        ) from error


def parameters_from_config(config, exclude: set[str] | None = None) -> dict:
    """Read the fields of a validated configuration.

    Args:
        config: Dataclass instance produced by ``load_config``.
        exclude (set[str] | None): Field names that must not be passed to the
            constructor, such as the registry key ``name``.

    Returns:
        dict: Field names mapped to their values.
    """
    excluded = exclude or set()
    return {
        item.name: getattr(config, item.name)
        for item in fields(config)
        if item.name not in excluded
    }
