from .vision_datamodule import VisionDataModule

class SegmentationDataModule(VisionDataModule):

    def __init__(
        self,
        root,
        annotation_type="semantic",
        annotation_format="indexed_mask",
        image_dir="images",
        mask_dir="masks",
        color_to_id=None,
        **kwargs,
    ):
        super().__init__(target_type=kwargs.pop("target_type", "mask"), **kwargs)
        self.root = root
        self.annotation_type = annotation_type
        self.annotation_format = annotation_format
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.color_to_id = color_to_id

    def create_dataset(self):
        """Build the segmentation dataset from the stored annotation settings.

        Returns:
            SegmentationDataset: Dataset produced by ``DatasetBuilder``.
        """
        from ...datasets import DatasetBuilder

        return DatasetBuilder.build({
            "type": "segmentation",
            "root": self.root,
            "annotation_type": self.annotation_type,
            "annotation_format": self.annotation_format,
            "image_dir": self.image_dir,
            "mask_dir": self.mask_dir,
            "color_to_id": self.color_to_id,
        })