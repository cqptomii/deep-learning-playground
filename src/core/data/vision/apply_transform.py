import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms import functional as F

class ApplyTransform(Dataset):
    """
    A wrapper class for applying transformations to a dataset.

    Args:
        dataset (Dataset): The original dataset to be wrapped.
        transform (callable, optional): A function/transform to apply to each sample in the dataset.
    """

    def __init__(
        self,
        dataset: Dataset,
        transform=None,
        target_type: str = "label"
    ):
        self.dataset = dataset
        self.transform = transform
        self.target_type = target_type

        if target_type not in ("label", "mask"):
            raise ValueError(f"Unsupported target type: {target_type}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        image, target = self.dataset[index]

        if self.transform is None:
            return image, target

        if self.target_type == "mask":

            ## Convert PIL images into typed torchvision tensors
            image = tv_tensors.Image(F.to_image(image))
            target = tv_tensors.Mask(F.pil_to_tensor(target).squeeze(0))

            ## Apply synchronized transformations
            image, target = self.transform(image, target)

            target = target.long()

        else:
            image = self.transform(image)

        return image, target