from pathlib import Path

import numpy as np
import torch
from PIL import Image


SUPPORTED_MASK_MODES = {"P", "L", "I", "I;16"}


def load_mask(
    path: str | Path,
    color_to_id: dict[tuple[int, int, int], int] | None = None,
) -> torch.Tensor:
    """
    Load a segmentation mask and return a 2D integer tensor.

    Supported formats:
        - P: Palette mask. Palette indices are preserved.
        - L: Grayscale class/instance ID mask.
        - I / I;16: Integer class/instance ID mask.
        - RGB: Requires a color_to_id mapping.

    Args:
        path: Path to the mask.
        color_to_id: Optional mapping from RGB colors to class/instance IDs.

    Returns:
        Tensor of shape [H, W], dtype torch.int64.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Mask not found: {path}")

    with Image.open(path) as mask:
        mode = mask.mode

        if mode == "RGB":
            if color_to_id is None:
                raise ValueError(
                    f"RGB mask found at {path}, but no color_to_id mapping "
                    "was provided."
                )

            array = _decode_rgb_mask(mask, color_to_id)

        elif mode in SUPPORTED_MASK_MODES:
            array = np.array(mask).copy()

        else:
            raise ValueError(
                f"Unsupported mask mode '{mode}' for {path}. "
                f"Supported modes: {SUPPORTED_MASK_MODES} and RGB with mapping."
            )

    if array.ndim != 2:
        raise ValueError(
            f"Expected a 2D mask, got shape {array.shape} for {path}."
        )

    return torch.from_numpy(array.astype(np.int64, copy=False))


def _decode_rgb_mask(
    mask: Image.Image,
    color_to_id: dict[tuple[int, int, int], int],
) -> np.ndarray:
    """
    Convert an RGB mask into a 2D integer ID mask.

    Each RGB color must be present in color_to_id.
    """

    rgb = np.asarray(mask.convert("RGB"))

    decoded = np.full(
        rgb.shape[:2],
        fill_value=-1,
        dtype=np.int64,
    )

    for color, class_id in color_to_id.items():
        color_array = np.asarray(color, dtype=np.uint8)

        if color_array.shape != (3,):
            raise ValueError(f"Invalid RGB color: {color}")

        if not isinstance(class_id, (int, np.integer)) or class_id < 0:
            raise ValueError(f"Invalid mask ID: {class_id}")

        matches = np.all(rgb == color_array, axis=-1)
        decoded[matches] = int(class_id)

    if np.any(decoded == -1):
        unknown_colors = np.unique(
            rgb[decoded == -1].reshape(-1, 3),
            axis=0,
        )

        raise ValueError(
            f"Unknown RGB colors in mask: {unknown_colors[:10].tolist()}"
        )

    return decoded