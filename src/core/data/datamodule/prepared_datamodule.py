from .datamodule import DataModule


class PreparedDataModule(DataModule):
    """DataModule whose loaders were already built by a dataset factory."""

    def __init__(self, loaders, batch_size=32, num_workers=0):
        super().__init__(batch_size, num_workers)
        self._loaders = tuple(loaders)

    def setup(self):
        """Do nothing. The loaders are already prepared.

        Returns:
            None
        """
        return None

    def dataloaders(self):
        """Return the train, validation and test loaders stored at construction.

        Returns:
            tuple: The three loaders passed to the constructor.
        """
        return self._loaders
