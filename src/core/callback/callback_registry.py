from ..config_loading import (
    copy_config,
    load_config,
    parameters_from_config,
    pop_required,
)


class CallbackRegistry:
    """Registry of callbacks addressed by the ``name`` key of their configuration."""

    _registry = {}

    @classmethod
    def register(cls, name: str, callback_class, config_class) -> None:
        """Register a callback class and the dataclass that validates its parameters.

        Args:
            name (str): Registry name. Stored in lowercase.
            callback_class: Callback class instantiated by ``build``.
            config_class: Dataclass describing the callback parameters.

        Raises:
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Callback '{key}' is already registered.")
        cls._registry[key] = {
            "callback": callback_class,
            "config": config_class,
        }

    @classmethod
    def build(cls, config: dict):
        """Build one callback from a configuration dictionary.

        Args:
            config (dict): Callback configuration. ``name`` selects the class
                and is not passed to its constructor.

        Returns:
            The constructed callback.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the name is missing, unknown, or a parameter is invalid.
        """
        config = copy_config(config)
        name = pop_required(config, "name")
        entry = cls._entry(name)
        loaded = load_config(entry["config"], {"name": name.lower(), **config})
        kwargs = parameters_from_config(loaded, exclude={"name"})
        return entry["callback"](**kwargs)

    @classmethod
    def build_all(cls, callbacks, visualizers=None, save_path: str = "visualizations") -> list:
        """Build the configured callbacks, then the logger and the visualization callback.

        Args:
            callbacks (dict | list | None): Either a mapping ``{name: parameters}``
                or a list of configuration dictionaries that each contain ``name``.
            visualizers (list | None): Visualizers attached to the visualization callback.
            save_path (str): Directory where the visualization callback writes its files.

        Returns:
            list: The user callbacks, followed by the metric logger and the
            visualization callback.

        Raises:
            TypeError: If ``callbacks`` is not a dictionary, a list, or ``None``.
            ValueError: If one of the callback configurations is invalid.
        """
        built = [cls.build(item) for item in cls._iter_configs(callbacks)]
        built.append(cls.build({"name": "metric_logger"}))
        built.append(
            cls.build(
                {
                    "name": "visualization_callback",
                    "visualizers": list(visualizers or []),
                    "save_path": save_path,
                }
            )
        )
        return built

    @classmethod
    def contains(cls, name: str) -> bool:
        """Return whether a callback name is registered.

        Args:
            name (str): Callback name. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the callback is registered.
        """
        if not isinstance(name, str):
            return False
        return name.strip().lower() in cls._registry

    @classmethod
    def _iter_configs(cls, callbacks):
        """Yield one configuration dictionary per requested callback.

        Args:
            callbacks (dict | list | None): A mapping of name to parameters,
                a list of configuration dictionaries, or no callbacks.

        Yields:
            dict: A configuration that contains ``name``.

        Raises:
            TypeError: If ``callbacks`` is not a dictionary, a list, or ``None``.
        """
        if callbacks is None:
            return
        if isinstance(callbacks, dict):
            for name, parameters in callbacks.items():
                item = dict(parameters or {})
                item["name"] = name
                yield item
            return
        if isinstance(callbacks, list):
            yield from callbacks
            return
        raise TypeError(
            "Callbacks must be a dictionary or a list. "
            f"Got {type(callbacks).__name__}."
        )

    @classmethod
    def _entry(cls, name: str) -> dict:
        entry = cls._registry.get(name.lower())
        if entry is None:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown callback: '{name}'. Registered callbacks: {available}."
            )
        return entry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Callback name must be a non-empty string.")
        return name.strip().lower()
