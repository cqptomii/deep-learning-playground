from ...config_loading import copy_config, load_config, pop_required


class DataModuleRegistry:
    """Registry of datamodules addressed by the dataset ``type`` key."""

    _registry = {}

    @classmethod
    def register(cls, name: str, config_class, factory) -> None:
        """Register the dataclass and factory for one datamodule type.

        Args:
            name (str): Dataset type, for example ``image`` or ``segmentation``.
            config_class: Dataclass describing the datamodule parameters.
            factory: Callable that receives the validated configuration.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the type is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Datamodule '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = {
            "config": config_class,
            "factory": factory,
        }

    @classmethod
    def build(cls, config: dict):
        """Build a datamodule from a configuration dictionary.

        Args:
            config (dict): Dataset configuration. ``type`` selects the datamodule.

        Returns:
            DataModule: The datamodule produced by the registered factory.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the type is missing, unknown, or a parameter is invalid.
        """
        config = copy_config(config)
        name = pop_required(config, "type")
        entry = cls._entry(name)
        loaded = load_config(entry["config"], {"type": name.lower(), **config})
        return entry["factory"](loaded)

    @classmethod
    def contains(cls, name: str) -> bool:
        """Return whether a datamodule type is registered.

        Args:
            name (str): Dataset type. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the type is registered.
        """
        if not isinstance(name, str):
            return False
        return name.strip().lower() in cls._registry

    @classmethod
    def _entry(cls, name: str) -> dict:
        entry = cls._registry.get(name.lower())
        if entry is None:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown datamodule type: '{name}'. "
                f"Registered datamodule types: {available}."
            )
        return entry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Datamodule type must be a non-empty string.")
        return name.strip().lower()
