import torch
from torchvision.transforms import v2
from .transform_registry import TransformRegistry

class TransformsWrapper:
    """
    A wrapper class for handling training and validation transforms.
    """
    def __init__(self,input_size=(32, 32), train_transforms : list = [], val_transforms : list = []):
        """ Initialization of the Wrapper class
        By default, transforms are empty lists

        Args:
            train_transforms (list): Transforms list for training data
            val_transforms (list): Transforms list for validation data
        """
        self.train_transforms : list  = train_transforms
        self.val_transforms : list = val_transforms
        self.input_size = input_size
        
        if val_transforms is None:
            self.val_transforms = default_image_transforms(self.input_size)
    
    def __add_to_transforms(self, transform, transforms_list : list, index : int = None):
        """Method to add a specific transform into a specific list of transforms (train or validation).
        By default, the transform is added to the end of the list.
        If an index is provided, the transform is inserted at that index.
        
        Args:
            transform (_type_): The transform to be added to the list.
            transforms_list (list): The list of transforms to which the new transform will be added.
            index (int, optional): The index at which to insert the transform. Defaults to None.
        """
        if index is not None:
            ## Check if the index is valid
            if index < 0 or index > len(transforms_list):
                print(f"Warning: Index {index} is out of bounds for train_transforms list. Appending to the end instead.")
                        
                transforms_list.append(transform)
            else:
                transforms_list.insert(index, transform)
        else:
            transforms_list.append(transform)
    
    
    def add_train_transform(self, transform, index : int = None):
        """Method to add a specific transform into the train transform list

        Args:
            transform (_type_): The transform to be added to the train transforms list.
            index (int, optional): The index at which to insert the transform. Defaults to None.
        """
        self.__add_to_transforms(transform, self.train_transforms, index)
    def add_val_transform(self, transform, index : int = None):
        """Method to add a specific transform into the validation transform list
        
        Args:
            transform (_type_): The transform to be added to the validation transforms list.
            index (int, optional): The index at which to insert the transform. Defaults to None.
        """
        self.__add_to_transforms(transform, self.val_transforms, index)
    
    ###
    ### SETTER Functions
    ###
    
    def set_train_transforms(self, transforms : list):
        """Method to set the train transforms

        Args:
            transforms (list): List of transforms dicts to be set for training data
        """
        self.train_transforms = TransformRegistry.get_transforms(transforms)
    def set_val_transforms(self, transforms : list):
        """Method to set the validation transforms
        
        Args:
            transforms (list): List of transforms to be set for validation data
        """
        self.val_transforms = transforms
    
    
    ###
    ### GETTER Functions
    ###
    
    def get_train_transforms(self):
        return v2.Compose(
            self.train_transforms
        ) 
    def get_val_transforms(self):
        return v2.Compose(
            self.val_transforms
        )


def default_image_transforms(image_size=(32, 32)):
    return [
        v2.Resize(image_size),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]


def build_split_transforms(image_size=None , train_ops=None, val_ops=None):
    """Build train and eval callables. Empty lists fall back to the ResNet default."""
    wrapper = TransformsWrapper(
        input_size=image_size,
        train_transforms=list(train_ops) if train_ops else default_image_transforms(),
        val_transforms=list(val_ops) if val_ops else default_image_transforms(),
    )
    return wrapper.get_train_transforms(), wrapper.get_val_transforms()


def default_segmentation_transforms(train: bool = False):
    """Geometric transforms apply to the image and the mask. Normalize stays on the image."""
    transforms = [v2.Resize((224, 224), antialias=True)]
    if train:
        transforms.append(v2.RandomHorizontalFlip(p=0.5))
    transforms.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return transforms


def build_segmentation_transforms(train_ops=None, val_ops=None):
    """Build joint image/mask transforms. Empty lists fall back to the segmentation default."""
    train_transforms = list(train_ops) if train_ops else default_segmentation_transforms(train=True)
    val_transforms = list(val_ops) if val_ops else default_segmentation_transforms(train=False)
    return v2.Compose(train_transforms), v2.Compose(val_transforms)
    
         
        
    