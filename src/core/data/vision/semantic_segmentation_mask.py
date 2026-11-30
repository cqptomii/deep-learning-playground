import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as F


def to_long_mask(mask) -> torch.Tensor:
    """Convert a PIL mask or a tensor into a long tensor.

    A singleton channel is removed. A mask that already has shape ``[H, W]``
    stays two-dimensional.

    Args:
        mask: PIL image or tensor produced by a dataset or a transform.

    Returns:
        torch.Tensor: Integer mask. Its rank is 2 for a single mask and 3 for
        a stack of masks.
    """
    if not torch.is_tensor(mask):
        mask = F.pil_to_tensor(mask)
    mask = mask.long()
    if mask.ndim == 3 and mask.shape[0] == 1:
        mask = mask.squeeze(0)
    return mask


class SemanticSegmentationMask(Dataset):
    """Read a classic segmentation mask as one class id per pixel.

    The source ids are preserved when no mapping is provided. A ``class_map``
    rewrites those ids for the training labels. Oxford-IIIT Pet can therefore
    send its trimap through ``{1: 1, 2: 0, 3: 0}`` without this class knowing
    that dataset.

    Args:
        dataset (Dataset): Dataset that returns an image and a mask.
        class_map (dict | None): Source id mapped to the id used by the loss.
        unmapped_id (int | None): Value given to a pixel whose source id is
            absent from ``class_map``. Absent ids are preserved when this is
            ``None``.

    Raises:
        ValueError: If ``class_map`` is not a dictionary.
    """

    def __init__(
        self,
        dataset: Dataset,
        class_map: dict | None = None,
        unmapped_id: int | None = None,
    ):
        if class_map is not None and not isinstance(class_map, dict):
            raise ValueError("class_map must be a dictionary of source id to label id.")
        self.dataset = dataset
        self.class_map = None if class_map is None else {
            int(source): int(label) for source, label in class_map.items()
        }
        self.unmapped_id = None if unmapped_id is None else int(unmapped_id)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        """Return the image and a semantic mask of shape ``[H, W]``.

        Args:
            index (int): Sample index.

        Returns:
            tuple: The image and a long mask of class ids.

        Raises:
            ValueError: If the mask is not a single 2D map.
        """
        image, mask = self.dataset[index]
        mask = to_long_mask(mask)
        if mask.ndim != 2:
            raise ValueError(
                "A semantic segmentation mask must have shape [H, W]. "
                f"Got {tuple(mask.shape)}."
            )
        return image, self._remap(mask)

    def _remap(self, mask: torch.Tensor) -> torch.Tensor:
        """Replace source ids according to ``class_map``.

        Args:
            mask (torch.Tensor): Mask whose values are the dataset ids.

        Returns:
            torch.Tensor: Mask whose values are the training ids.
        """
        if not self.class_map:
            return mask

        remapped = mask.clone()
        if self.unmapped_id is not None:
            remapped = torch.full_like(mask, self.unmapped_id)
        for source, label in self.class_map.items():
            remapped = torch.where(mask == source, label, remapped)
        return remapped
