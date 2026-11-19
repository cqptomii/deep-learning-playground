class SplitterRegistry:
    """Registry of dataset splitting strategies."""

    _registry = {}

    @classmethod
    def register(cls, name: str, factory) -> None:
        """Register a splitter factory.

        Args:
            name (str): Strategy name. Stored in lowercase.
            factory: Callable that receives ``random_seed`` and optional parameters.

        Raises:
            TypeError: If ``factory`` is not callable.
            ValueError: If the name is empty or already registered.
        """
        key = cls._normalize(name)
        if key in cls._registry:
            raise ValueError(f"Splitter '{key}' is already registered.")
        if not callable(factory):
            raise TypeError("factory must be callable.")
        cls._registry[key] = factory

    @classmethod
    def build(cls, name: str, random_seed: int | None = None, **kwargs):
        """Build the splitter registered under ``name``.

        Args:
            name (str): Splitter strategy, for example ``random`` or ``stratified``.
            random_seed (int | None): Seed forwarded to the splitter.
            **kwargs: Extra parameters accepted by the splitter factory.

        Returns:
            The constructed splitter.

        Raises:
            ValueError: If the name is empty or unknown.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Splitter name must be a non-empty string.")
        key = name.strip().lower()
        factory = cls._registry.get(key)
        if factory is None:
            available = ", ".join(sorted(cls._registry)) or "none"
            raise ValueError(
                f"Unknown splitter: '{name}'. Registered splitters: {available}."
            )
        return factory(random_seed=random_seed, **kwargs)

    @classmethod
    def get_splitter(cls, name: str, random_seed: int | None = None, **kwargs):
        """Build a splitter.

        Args:
            name (str): Splitter strategy.
            random_seed (int | None): Seed forwarded to the splitter.
            **kwargs: Extra parameters accepted by the splitter factory.

        Returns:
            The splitter produced by ``build``.
        """
        return cls.build(name, random_seed=random_seed, **kwargs)

    @classmethod
    def contains(cls, name: str) -> bool:
        """Return whether a splitter strategy is registered.

        Args:
            name (str): Strategy name. The comparison ignores case and surrounding spaces.

        Returns:
            bool: True when the strategy is registered.
        """
        if not isinstance(name, str):
            return False
        return name.strip().lower() in cls._registry

    @staticmethod
    def _normalize(name: str) -> str:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Splitter name must be a non-empty string.")
        return name.strip().lower()
