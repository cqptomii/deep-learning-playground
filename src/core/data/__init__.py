from .dataset_zoo import DatasetZoo
from .vision import *
from .datamodule import DataModuleBuilder, get_data_module
from .datasets import DatasetBuilder, DatasetRegistry

def get_dataset(dataset_config: dict):
    """Build the train, validation and test loaders for a dataset configuration.

    Args:
        dataset_config (dict): Dataset configuration forwarded to ``DataModuleBuilder``.

    Returns:
        tuple: Train, validation and test ``DataLoader`` instances.
    """
    return DataModuleBuilder.build(dataset_config).dataloaders()


__version__ = "1.0.0"

__all__ = [
    "DatasetZoo",
    "DatasetBuilder",
    "DatasetRegistry",
    "DataModuleBuilder",
    "get_dataset",
    "ApplyTransform",
    "TransformsWrapper",
]
