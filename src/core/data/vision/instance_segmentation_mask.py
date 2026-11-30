import torch
from torch.utils.data import Dataset

from .semantic_segmentation_mask import to_long_mask


class InstanceSegmentationMask(Dataset):
    """Read an instance mask as one instance id per pixel.

    A two-dimensional mask is already an instance-id map: 0 is the background
    and each positive value is one instance. A stack of binary masks, or a
    list of those masks, is encoded as 1..N in the order received.

    Args:
        dataset (Dataset): Dataset that returns an image and an instance target.
    """

    def __init__(self, dataset: Dataset):
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        """Return the image and an instance-id mask of shape ``[H, W]``.

        Args:
            index (int): Sample index.

        Returns:
            tuple: The image and a long mask of instance ids.

        Raises:
            ValueError: If the target cannot be read as an instance mask.
        """
        image, target = self.dataset[index]
        return image, self._encode(target)

    def _encode(self, target) -> torch.Tensor:
        """Normalize one dataset target into an instance-id mask.

        Args:
            target: A 2D id mask, a binary stack ``[N, H, W]``, or a sequence
                of 2D masks. A tuple may also start with one of those masks
                and continue with boxes or labels.

        Returns:
            torch.Tensor: Long mask of shape ``[H, W]``.

        Raises:
            ValueError: If the target shape or its values are not supported.
        """
        masks = _instance_masks(target)
        if isinstance(masks, list):
            return _encode_binary_masks(masks)

        ## Convert the mask to a long tensor mask
        mask = to_long_mask(masks)
        
        ## Convert a 3D mask to a 2D instance-id map if it is binary
        if mask.ndim == 2:
            return mask
        if mask.ndim == 3 and mask.shape[0] > 1 and _is_binary(mask):
            return _encode_binary_masks([channel for channel in mask])
        raise ValueError(
            "An instance mask must be an id map [H, W] or a stack of binary "
            f"masks [N, H, W]. Got shape {tuple(mask.shape)}."
        )


def _instance_masks(target):
    """Select the mask content from a dataset target.

    Args:
        target: Target returned with the image.

    Returns:
        The mask tensor or the list of mask tensors.

    Raises:
        ValueError: If a sequence does not contain a mask.
    """
    if isinstance(target, (list, tuple)):
        if not target:
            raise ValueError("Instance segmentation received an empty target.")
        if all(_is_mask(item) for item in target):
            return list(target)
        if _is_mask(target[0]):
            return target[0]
        raise ValueError("The instance target does not start with a mask.")
    return target


def _is_mask(value) -> bool:
    """Return whether a value can be converted to a mask tensor.

    Args:
        value: Candidate mask.

    Returns:
        bool: True for a tensor or a PIL image.
    """
    return torch.is_tensor(value) or hasattr(value, "mode")


def _is_binary(mask: torch.Tensor) -> bool:
    """Return whether every value is 0 or 1.

    Args:
        mask (torch.Tensor): Mask to inspect.

    Returns:
        bool: True when the mask contains only binary values.
    """
    values = torch.unique(mask)
    return all(int(value) in (0, 1) for value in values)


def _encode_binary_masks(masks: list) -> torch.Tensor:
    """Paint each binary mask with its instance id.

    Args:
        masks (list): Binary masks in instance order. The first mask becomes id 1.

    Returns:
        torch.Tensor: Long mask of shape ``[H, W]``.

    Raises:
        ValueError: If the list is empty or the spatial sizes differ.
    """
    if not masks:
        raise ValueError("Instance segmentation received no masks.")

    encoded = torch.zeros_like(to_long_mask(masks[0]))
    for instance_id, mask in enumerate(masks, start=1):
        current = to_long_mask(mask)
        if current.shape != encoded.shape:
            raise ValueError(
                "Instance masks must share the same spatial size. "
                f"Got {tuple(current.shape)} and {tuple(encoded.shape)}."
            )
        encoded = torch.where(current > 0, instance_id, encoded)
    return encoded
