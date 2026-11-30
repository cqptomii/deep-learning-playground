from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.transforms.v2 import functional as F


def _as_mask(target) -> tv_tensors.Mask:
    """Convert a PIL mask or a tensor into a two-dimensional mask tensor.

    ``to_image`` lives on ``torchvision.transforms.v2.functional``. A single
    channel is removed so geometric transforms see one class id per pixel.

    Args:
        target: PIL image or tensor returned as the dataset target.

    Returns:
        tv_tensors.Mask: Mask of shape ``[H, W]``.
    """
    mask = F.to_image(target)
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask.squeeze(0)
    return tv_tensors.Mask(mask)


class ApplyTransform(Dataset):
    """Apply one transform to an image and optionally to its target.

    Args:
        dataset (Dataset): Dataset that returns an image and a target.
        transform (callable, optional): Transform applied to the sample.
        target_type (str): ``label`` transforms the image only. ``mask``
            transforms the image and the mask together.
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

            ## v2 tensors keep nearest-neighbor interpolation on the mask.
            image = F.to_image(image)
            target = _as_mask(target)

            ## Apply synchronized transformations
            image, target = self.transform(image, target)

            target = target.long()

        else:
            image = self.transform(image)

        return image, target