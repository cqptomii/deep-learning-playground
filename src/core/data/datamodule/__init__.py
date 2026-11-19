from .datamodule import DataModule
from .datamodule_builder import DataModuleBuilder
from .datamodule_registry import DataModuleRegistry
from .register_datamodules import register_datamodules
from .vision.image_datamodule import ImageDataModule
from .vision.segmentation_datamodule import SegmentationDataModule

register_datamodules()


def get_data_module(
    dataset_config: dict,
    batch_size: int = 32,
    num_workers: int = 4,
) -> DataModule:
    """Build a datamodule from a configuration dictionary.

    Args:
        dataset_config (dict): Dataset configuration, including ``type``.
        batch_size (int): Batch size used when the configuration omits it.
        num_workers (int): Worker count used when the configuration omits it.

    Returns:
        DataModule: The datamodule produced by ``DataModuleBuilder``.
    """
    config = dict(dataset_config)
    config.setdefault("batch_size", batch_size)
    config.setdefault("num_workers", num_workers)
    return DataModuleBuilder.build(config)


__version__ = "1.0.0"

__all__ = [
    "DataModule",
    "DataModuleBuilder",
    "DataModuleRegistry",
    "ImageDataModule",
    "SegmentationDataModule",
    "get_data_module",
]
