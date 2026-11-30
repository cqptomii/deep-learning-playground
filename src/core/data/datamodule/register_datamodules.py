from ...configs.dataset import (
    ImageDatasetConfig,
    SegmentationDataConfig,
    TorchDatasetConfig,
    TorchvisionDatasetConfig,
)
from ..dataset_zoo import DatasetZoo
from .datamodule_registry import DataModuleRegistry
from .prepared_datamodule import PreparedDataModule
from .vision.image_datamodule import ImageDataModule
from .vision.segmentation_datamodule import SegmentationDataModule

_REGISTERED = False


def _require_data_path(config) -> None:
    """Reject a datamodule configuration whose data path is empty.

    Args:
        config: Validated dataset configuration.

    Raises:
        ValueError: If ``data_path`` is empty or contains only spaces.
    """
    if not str(config.data_path).strip():
        raise ValueError("data_path is required to build a datamodule.")


def build_image_datamodule(config: ImageDatasetConfig) -> ImageDataModule:
    """Build an image-folder datamodule.

    Args:
        config (ImageDatasetConfig): Validated image dataset configuration.

    Returns:
        ImageDataModule: Datamodule that loads the folder through ``DatasetBuilder``.

    Raises:
        ValueError: If ``data_path`` is empty.
    """
    _require_data_path(config)
    return ImageDataModule(
        root=config.data_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_transform=config.train_transform,
        eval_transform=config.eval_transform,
        split_strategy=config.splitting.strategy,
        split_ratio=tuple(config.splitting.ratio),
        random_seed=config.splitting.random_seed,
        target_type=config.target_type or "label",
    )


def build_segmentation_datamodule(config: SegmentationDataConfig) -> SegmentationDataModule:
    """Build a segmentation datamodule.

    Args:
        config (SegmentationDataConfig): Validated segmentation configuration,
            including the annotation type, the mask format and the color map.

    Returns:
        SegmentationDataModule: Datamodule that loads image and mask pairs.

    Raises:
        ValueError: If ``data_path`` is empty.
    """
    _require_data_path(config)
    return SegmentationDataModule(
        root=config.data_path,
        annotation_type=config.annotation_type,
        annotation_format=config.annotation_format,
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        color_to_id=config.color_to_id,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        train_transform=config.train_transform,
        eval_transform=config.eval_transform,
        split_strategy=config.splitting.strategy,
        split_ratio=tuple(config.splitting.ratio),
        random_seed=config.splitting.random_seed,
    )


def build_torch_datamodule(config):
    """Build loaders for a dataset hosted by torch or torchvision.

    Args:
        config: Validated torch or torchvision dataset configuration.
            A type containing ``vision`` selects torchvision.

    Returns:
        PreparedDataModule: Datamodule that returns the loaders already built.

    Raises:
        ValueError: If ``data_path`` is empty.
    """
    _require_data_path(config)
    library = "torchvision" if "vision" in config.type else "torch"
    validation_ratio = getattr(config, "validation_ratio", (0.7, 0.15))
    
    dataset_kwargs = {}
    
    if config.target_type:
        dataset_kwargs["target_type"] = config.target_type
    
    annotation_type = getattr(config, "annotation_type", None)
    if annotation_type is not None:
        dataset_kwargs["annotation_type"] = annotation_type
    
    class_map = getattr(config, "class_map", None)
    if class_map is not None:
        dataset_kwargs["class_map"] = class_map
    
    loaders = DatasetZoo.get_dataloaders(
        dataset_name=config.name,
        library=library,
        root=config.data_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        download=config.download,
        validation_ratio=validation_ratio,
        split_strategy=config.splitting.strategy,
        random_seed=config.splitting.random_seed,
        train_transform=config.train_transform,
        eval_transform=config.eval_transform,
        **dataset_kwargs,
    )
    return PreparedDataModule(
        loaders,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
    )


def register_datamodules() -> None:
    """Register the image, segmentation, torch and torchvision datamodules.

    A second call does nothing.
    """
    global _REGISTERED
    if _REGISTERED:
        return

    DataModuleRegistry.register("image", ImageDatasetConfig, build_image_datamodule)
    DataModuleRegistry.register(
        "segmentation",
        SegmentationDataConfig,
        build_segmentation_datamodule,
    )
    DataModuleRegistry.register(
        "torch_vision",
        TorchvisionDatasetConfig,
        build_torch_datamodule,
    )
    DataModuleRegistry.register(
        "torchvision",
        TorchvisionDatasetConfig,
        build_torch_datamodule,
    )
    DataModuleRegistry.register(
        "torch_dataset",
        TorchDatasetConfig,
        build_torch_datamodule,
    )
    DataModuleRegistry.register("torch", TorchDatasetConfig, build_torch_datamodule)
    _REGISTERED = True
