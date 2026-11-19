from .datamodule_registry import DataModuleRegistry


class DataModuleBuilder:
    """Build a datamodule from a configuration dictionary."""

    @classmethod
    def build(cls, config: dict):
        """Build a datamodule after registering the built-in types.

        Args:
            config (dict): Dataset configuration forwarded to ``DataModuleRegistry``.

        Returns:
            DataModule: The constructed datamodule.
        """
        from .register_datamodules import register_datamodules

        register_datamodules()
        return DataModuleRegistry.build(config)
