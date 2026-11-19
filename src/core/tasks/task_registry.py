from ..config_loading import copy_config, load_config, pop_required


class TaskRegistry:
    """Registry of tasks addressed by the ``type`` key of their configuration."""

    _registry = {}

    @classmethod
    def register(cls, name: str, config_class, factory) -> None:
        """Register the dataclass and factory used to build one task.

        Args:
            name (str): Task type stored in lowercase, for example ``classification``.
            config_class: Dataclass describing the task parameters.
            factory: Callable that receives the validated configuration and returns a task.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Task '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = {
            "config": config_class,
            "factory": factory,
        }

    @classmethod
    def build(cls, config: dict):
        """Build a task from a configuration dictionary.

        Args:
            config (dict): Task configuration. ``type`` selects the task.
                A ``metrics`` block with ``train`` and ``test`` lists is accepted.

        Returns:
            The task produced by the registered factory.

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
        """Return whether a task type is registered.

        Args:
            name (str): Task type. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the task is registered.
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
                f"Unknown task: '{name}'. Registered tasks: {available}."
            )
        return entry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Task type must be a non-empty string.")
        return name.strip().lower()
