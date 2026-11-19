from ..config_loading import copy_config, load_config, pop_required


class SchedulerRegistry:
    """Registry of schedulers addressed by the ``name`` key of their configuration."""

    _registry = {}

    @classmethod
    def register(cls, name: str, config_class, factory) -> None:
        """Register the dataclass and factory used to build one scheduler.

        Args:
            name (str): Registry name. Stored in lowercase.
            config_class: Dataclass describing the scheduler parameters.
            factory: Callable that receives the configuration, the optimizer,
                and optionally the training loader and the number of epochs.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Scheduler '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = {
            "config": config_class,
            "factory": factory,
        }

    @classmethod
    def build(cls, config: dict | None, optimizer, loader=None, epochs: int | None = None):
        """Build a scheduler from a configuration dictionary.

        Args:
            config (dict | None): Scheduler configuration, including ``name``.
                ``None`` means that no scheduler is used.
            optimizer: Optimizer whose learning rate is scheduled.
            loader: Training loader. Used by schedules that need the number of steps.
            epochs (int | None): Number of training epochs, used by ``one_cycle``
                when the configuration does not set it.

        Returns:
            The constructed scheduler, or ``None`` when ``config`` is ``None``.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the name is missing, unknown, or a parameter is invalid.
        """
        if config is None:
            return None

        config = copy_config(config)
        name = pop_required(config, "name")
        entry = cls._entry(name)
        loaded = load_config(entry["config"], {"name": name.lower(), **config})
        return entry["factory"](
            loaded,
            optimizer,
            loader=loader,
            epochs=epochs,
        )

    @classmethod
    def contains(cls, name: str) -> bool:
        """Return whether a scheduler name is registered.

        Args:
            name (str): Scheduler name. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the scheduler is registered.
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
                f"Unknown scheduler: '{name}'. Registered schedulers: {available}."
            )
        return entry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Scheduler name must be a non-empty string.")
        return name.strip().lower()
