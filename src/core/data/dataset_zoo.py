import inspect
from typing import Any, Callable, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets

from .splitter import SplitterRegistry
from .vision import ApplyTransform, InstanceSegmentationMask, SemanticSegmentationMask


def _accepts(dataset_class, name: str) -> bool:
    """Return whether a dataset constructor accepts a parameter.

    Args:
        dataset_class: Dataset constructor.
        name (str): Parameter name.

    Returns:
        bool: True when the parameter is explicit or the constructor accepts
        arbitrary keywords.
    """
    parameters = inspect.signature(dataset_class.__init__).parameters
    if name in parameters:
        return True
    return any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _dataset_kwargs(dataset_class, train: bool, target_type: str | None) -> dict:
    """Build the split and target arguments accepted by one dataset class.

    Datasets such as CIFAR expose ``train``. Oxford-IIIT Pet exposes ``split``
    and ``target_types`` instead.

    Args:
        dataset_class: Dataset constructor.
        train (bool): True for the training portion and False for the test portion.
        target_type (str | None): ``segmentation`` or ``mask`` requests mask targets.

    Returns:
        dict: Keyword arguments for the dataset constructor.
    """
    kwargs = {}
    if _accepts(dataset_class, "train"):
        kwargs["train"] = train
        
    elif _accepts(dataset_class, "split"):
        split_parameter = inspect.signature(dataset_class.__init__).parameters["split"]
        if train and split_parameter.default == "trainval":
            kwargs["split"] = "trainval"
        else:
            kwargs["split"] = "train" if train else "test"
    if target_type in {"segmentation", "mask"} and _accepts(dataset_class, "target_types"):
        kwargs["target_types"] = "segmentation"
    return kwargs


def _prepare_mask_dataset(dataset, transform, annotation_type: str | None, class_map: dict | None):
    """Apply a joint image and mask transform, then normalize the mask ids.

    Args:
        dataset: Source of image and mask pairs.
        transform: Transform called with both the image and the mask.
        annotation_type (str | None): ``semantic`` or ``instance``. A missing
            value selects a semantic mask.
        class_map (dict | None): Source ids rewritten for a semantic mask.

    Returns:
        Dataset: The wrapped dataset.
    """
    prepared = ApplyTransform(dataset, transform, target_type="mask")
    if annotation_type == "instance":
        return InstanceSegmentationMask(prepared)
    return SemanticSegmentationMask(prepared, class_map=class_map)


class DatasetZoo:
    """A class that provides access to pre-trained datasets from torchvision."""

    _DATASET_LIBRARIES: dict[str, Any] = {
        "torchvision": datasets,
    }
    
    @classmethod
    def get_dataset_class(
        cls,
        dataset_name: str,
        library: str = "torchvision",
    ) -> Callable[..., Any]:
        """ Class Method to get the constructor of the dataset class

        Args:
            dataset_name (str): The name of the dataset to retrieve.
            library (str, optional): The library from which to retrieve the dataset. Defaults to "torchvision".

        Raises:
            ValueError: If the dataset is not found in the specified library.
            ValueError: If the library is not supported.

        Returns:
            Callable[..., Any]: The constructor of the dataset class.
        """
        try:
            dataset_library = cls._DATASET_LIBRARIES[library]
            
        ## Handle the case where the library is not supported
        except KeyError as error:
            supported = ", ".join(sorted(cls._DATASET_LIBRARIES.keys()))
            raise ValueError(
                f"Unsupported dataset library: {library!r}. "
                f"Supported libraries: {supported}."
            ) from error

        ## Get the dataset class from the specified library
        dataset_class = getattr(dataset_library, dataset_name, None)

        ## Handle the case where the dataset class is not found or is not callable
        if dataset_class is None or not callable(dataset_class):
            
            ## Check with the dataset name in uppercase and lowercase
            dataset_class = getattr(dataset_library, dataset_name.upper(), None)
            if dataset_class is None or not callable(dataset_class):
                dataset_class = getattr(dataset_library, dataset_name.lower(), None)
                if dataset_class is None or not callable(dataset_class):
                    raise ValueError(
                        f"Dataset {dataset_name!r} was not found in {library!r}."
                    )

        return dataset_class
    
    
    @classmethod
    def get_dataloaders(
        self,
        dataset_name: str,
        library: str = "torchvision",
        root: str = "./data",
        batch_size: int = 32,
        num_workers: int = 0,
        download: bool = False,
        validation_ratio: Tuple[float, float] | list[float] = (0.7, 0.15),
        split_strategy: str = "random",
        random_seed: int | None = None,
        **dataset_kwargs: Any,
    ) -> tuple[DataLoader, DataLoader, DataLoader]:
        """ Get DataLoaders for the specified dataset, splitting it into training, validation, and test sets.

        Args:
            dataset_name (str): _description_
            library (str, optional): _description_. Defaults to "torchvision".
            root (str, optional): _description_. Defaults to "./data".
            batch_size (int, optional): _description_. Defaults to 32.
            num_workers (int, optional): _description_. Defaults to 0.
            validation_ratio (float, optional): _description_. Defaults to 0.15.
            split_strategy (str, optional): _description_. Defaults to "random".
            download (bool, optional): _description_. Defaults to False.
            random_seed (int | None, optional): _description_. Defaults to None.

        Raises:
            ValueError: _description_

        Returns:
            tuple[DataLoader, DataLoader, DataLoader]: _description_
        """
        if isinstance(validation_ratio, (tuple, list)):
            if len(validation_ratio) < 2:
                raise ValueError(
                    "validation_ratio must contain the train and validation ratios."
                )
            split_ratio = tuple(validation_ratio[:2])
        elif isinstance(validation_ratio, (int, float)) and 0 < validation_ratio < 1:
            split_ratio = (validation_ratio, 0.0)
        else:
            raise ValueError(
                "validation_ratio must be a number between 0 and 1 or a "
                "train/validation ratio pair."
            )

        dataset_class = self.get_dataset_class(dataset_name, library)
        
        ## Get the transforms from the dataset_kwargs if they exist
        train_transform = dataset_kwargs.pop("train_transform", None)
        eval_transform = dataset_kwargs.pop("eval_transform", None)
        
        ## Get the target_type and annotation_type from the dataset_kwargs if they exist
        target_type = dataset_kwargs.pop("target_type", None)
        annotation_type = dataset_kwargs.pop("annotation_type", None)
        
        ## Get the class_map from the dataset_kwargs if it exists
        class_map = dataset_kwargs.pop("class_map", None)
        ## Choose whether to use a mask based on the target_type and annotation_type
        uses_mask = target_type in {"segmentation", "mask"} or annotation_type in {
            "semantic",
            "instance",
        }

        ## Apply the transforms to the datasets
        train_dataset = dataset_class(
            root=root,
            download=download,
            **_dataset_kwargs(dataset_class, train=True, target_type=target_type),
            **dataset_kwargs,
        )

        test_dataset = dataset_class(
            root=root,
            download=download,
            **_dataset_kwargs(dataset_class, train=False, target_type=target_type),
            **dataset_kwargs,
        )
        
        ## Split the train dataset into train and validation subsets
        splitter = SplitterRegistry.build(split_strategy, random_seed=random_seed)
        train_subset, validation_subset, _held_out = splitter.split(
            train_dataset,
            split_ratio,
        )[0]

        ## Prepare the masks if the dataset uses masks
        if uses_mask:
            train_subset = _prepare_mask_dataset(
                train_subset,
                train_transform,
                annotation_type,
                class_map,
            )
            validation_subset = _prepare_mask_dataset(
                validation_subset,
                eval_transform,
                annotation_type,
                class_map,
            )
            test_dataset = _prepare_mask_dataset(
                test_dataset,
                eval_transform,
                annotation_type,
                class_map,
            )
        else:
            ## Apply the transforms to the datasets if they exist
            if train_transform is not None:
                train_subset.dataset.transform = train_transform
            if eval_transform is not None:
                validation_subset.dataset.transform = eval_transform
                test_dataset.transform = eval_transform
        
        ## Return the DataLoaders for the train, validation, and test datasets      
        return (
            DataLoader(
                train_subset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
            ),
            DataLoader(
                validation_subset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            ),
            DataLoader(
                test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
            ),
        )
    
    @staticmethod
    def get_dataset(dataset_name: str,
                    batch_size: int = 32, 
                    shuffle: bool = True,
                    num_workers: int = 0,
                    **kwargs):
        """
        Get a pre-trained dataset from torchvision.

        Args:
            dataset_name (str): The name of the dataset to retrieve.
            batch_size (int): The batch size for the DataLoader.
            shuffle (bool): Whether to shuffle the data in the DataLoader.
            num_workers (int): The number of worker processes to use for data loading.
            **kwargs: Additional keyword arguments to pass to the dataset constructor.
        Returns:
            DataLoader: A DataLoader for the requested dataset.
        """
        dataset = datasets.__dict__[dataset_name](
            **kwargs
            )
        
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )