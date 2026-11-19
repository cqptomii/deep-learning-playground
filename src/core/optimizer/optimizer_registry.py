from ..config_loading import copy_config, load_config, parameters_from_config, pop_required


class OptimizerRegistry:
    """Registry of optimizers addressed by the ``name`` key of their configuration."""

    _registry = {}

    @classmethod
    def register(cls, name: str, optimizer_class, config_class):
        """Register an optimizer class with the dataclass that validates its parameters.

        Args:
            name (str): Registry name. Stored in lowercase.
            optimizer_class: PyTorch optimizer class used as the factory.
            config_class: Dataclass describing the optimizer parameters.

        Raises:
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Optimizer '{key}' is already registered.")

        cls._registry[key] = {
            "optimizer": optimizer_class,
            "config": config_class
        }

    @classmethod
    def build(cls, config: dict, parameters):
        """Build an optimizer from its configuration dictionary.

        The ``name`` key selects the optimizer. It is not forwarded to PyTorch.

        Args:
            config (dict): Optimizer configuration, including ``name``.
            parameters: Model parameters passed to the PyTorch optimizer.

        Returns:
            torch.optim.Optimizer: The constructed optimizer.

        Raises:
            TypeError: If ``config`` is not a dictionary.
            ValueError: If the name is missing, unknown, or a parameter is invalid.
        """
        config = copy_config(config)
        name = pop_required(config, "name")
        entry = cls._entry(name)
        loaded = load_config(entry["config"], {"name": name.lower(), **config})
        kwargs = parameters_from_config(loaded, exclude={"name"})
        return entry["optimizer"](parameters, **kwargs)

    @classmethod
    def get(cls, config: dict, model_parameters):
        """Build an optimizer. Equivalent to ``build``.

        Args:
            config (dict): Optimizer configuration, including ``name``.
            model_parameters: Model parameters passed to the PyTorch optimizer.

        Returns:
            torch.optim.Optimizer: The constructed optimizer.
        """
        return cls.build(config, model_parameters)

    @classmethod
    def contains(cls, name: str) -> bool:
        """Return whether an optimizer name is registered.

        Args:
            name (str): Optimizer name. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the optimizer is registered.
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
                f"Unknown optimizer: '{name}'. Registered optimizers: {available}."
            )
        return entry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Optimizer name must be a non-empty string.")
        return name.strip().lower()
