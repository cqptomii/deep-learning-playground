from pathlib import Path
from typing import Literal

from PIL import Image
from torch.utils.data import Dataset

from .mask_loader import load_mask


IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def _index_images(directory: Path) -> dict[str, Path]:
    """
    Index files by their filename stem.

    Example:
        sample.png -> sample
        sample.jpg -> sample
    """

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Segmentation directory not found: {directory}"
        )

    files = {}

    for path in sorted(directory.iterdir()):

        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        if path.stem in files:
            raise ValueError(
                f"Duplicate filename stem '{path.stem}' in {directory}."
            )

        files[path.stem] = path

    return files


class SegmentationDataset(Dataset):
    """
    Dataset for semantic and instance segmentation.

    Expected directory structure:

        root/
            images/
                sample_001.png
                sample_002.png

            masks/
                sample_001.png
                sample_002.png

    Each image must have a corresponding mask with the same filename stem.

    Annotation types:
        - semantic: Pixel values represent semantic class IDs.
        - instance: Pixel values represent individual instance IDs.

    Both types return a 2D integer mask.
    """

    def __init__(
        self,
        root: str | Path,
        annotation_type: Literal["semantic", "instance"] = "semantic",
        image_dir: str = "images",
        mask_dir: str = "masks",
        color_to_id: dict[tuple[int, int, int], int] | None = None,
    ):
        self.root = Path(root)

        if annotation_type not in {"semantic", "instance"}:
            raise ValueError(
                f"Unsupported annotation type: {annotation_type}"
            )

        self.annotation_type = annotation_type
        self.color_to_id = color_to_id

        images = _index_images(self.root / image_dir)
        masks = _index_images(self.root / mask_dir)

        self._validate_pairs(images, masks)

        self.samples = [
            (images[stem], masks[stem])
            for stem in sorted(images)
        ]

    def _validate_pairs(
        self,
        images: dict[str, Path],
        masks: dict[str, Path],
    ) -> None:

        missing_masks = sorted(set(images) - set(masks))
        missing_images = sorted(set(masks) - set(images))

        if missing_masks or missing_images:
            raise ValueError(
                f"Image and mask filenames do not match in {self.root}. "
                f"Missing masks: {missing_masks[:5]}. "
                f"Missing images: {missing_images[:5]}."
            )

        if not images:
            raise FileNotFoundError(
                f"No image/mask pairs found in {self.root}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):

        image_path, mask_path = self.samples[index]

        with Image.open(image_path) as img:
            image = img.convert("RGB")

        mask = load_mask(
            mask_path,
            color_to_id=self.color_to_id,
        )

        if image.size != (mask.shape[1], mask.shape[0]):
            raise ValueError(
                f"Image and mask dimensions do not match: "
                f"{image_path} {image.size} vs "
                f"{mask_path} {(mask.shape[1], mask.shape[0])}."
            )

        return image, mask